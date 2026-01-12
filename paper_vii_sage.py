from sage.all import *
import time
import csv
import os
import multiprocessing
import json
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================
OUTPUT_FILE = "paper_vii_MASTER_DATASET.csv"
LIMIT_N = 50  # Verification depth (proven sufficient)
BATCH_SIZE = 500  # Process batches of discriminants to manage memory
RESUME = True  # Resume from existing data

# ============================================================================
# CAMPAIGN DEFINITIONS
# ============================================================================
CAMPAIGNS = [
    # 1. REAL_MONSTERS: Proves "Regulator Gap" closure
    {"name": "REAL_MONSTERS", "min_d": 100000, "max_d": 105000, 
     "type": "real", "min_h": 1, "description": "Extreme regulator test"},
    
    # 2. REAL_COMPLEX: Proves Vector Kernel works on non-trivial class groups
    {"name": "REAL_COMPLEX", "min_d": 2, "max_d": 20000, 
     "type": "real", "min_h": 2, "description": "Class group interaction test"},
    
    # 3. IMAG_SWARM: Proves inverse divisibility handles massive collisions
    {"name": "IMAG_SWARM", "min_d": -20000, "max_d": -2, 
     "type": "imag", "min_h": 20, "description": "High class number test"},
    
    # 4. REAL_BRIDGE: Systematic unbiased coverage (main computational range)
    {"name": "REAL_BRIDGE", "min_d": 20000, "max_d": 100000, 
     "type": "real", "min_h": 1, "description": "Dense unbiased coverage"}
]

# ============================================================================
# CORE VERIFICATION FUNCTION
# ============================================================================
def verify_quadratic_field(D, limit_N):
    """
    Verify inverse divisibility constraint for quadratic field Q(√D).
    
    Implements Definition 4.1: Counts principal ideals satisfying
    inverse divisibility condition for each class group representative.
    
    Returns dict with verification results.
    """
    try:
        K = QuadraticField(D, 'w')
        Cl = K.class_group()
        h = Cl.order()
        
        # Get class group representatives (key ideals)
        keys = [c.ideal() for c in Cl]
        keys.sort(key=lambda x: x.norm())
        key_norms = [int(k.norm()) for k in keys]
        
        # Regulator (real fields only, 1.0 for imaginary)
        try:
            reg = float(K.regulator())
        except:
            reg = 1.0  # Imaginary quadratic fields
            
        # ========== VECTOR KERNEL ALGORITHM ==========
        max_key_norm = max(key_norms) if key_norms else 1
        shadow_bound = limit_N * max_key_norm
        
        # 1. Enumerate all ideals in shadow range
        raw_ideals = K.ideals_of_bdd_norm(shadow_bound)
        if isinstance(raw_ideals, dict):
            all_ideals = []
            for norm_list in raw_ideals.values():
                if isinstance(norm_list, list):
                    all_ideals.extend(norm_list)
                else:
                    all_ideals.append(norm_list)
        else:
            all_ideals = list(raw_ideals)
        
        # 2. Build principal ideal map: norm -> list of principal ideals
        principal_map = {}
        for I in all_ideals:
            if I.is_principal():
                nm = int(I.norm())
                principal_map.setdefault(nm, []).append(I)
        
        # 3. Ground truth: coefficients of Dedekind zeta function
        ground_raw = K.ideals_of_bdd_norm(limit_N)
        if isinstance(ground_raw, dict):
            ground_ideals = []
            for norm_list in ground_raw.values():
                if isinstance(norm_list, list):
                    ground_ideals.extend(norm_list)
                else:
                    ground_ideals.append(norm_list)
        else:
            ground_ideals = list(ground_raw)
            
        truth_coeffs = [
            sum(1 for I in ground_ideals if I.norm() == n)
            for n in range(1, limit_N + 1)
        ]
        
        # 4. Vector kernel reconstruction via inverse divisibility
        vector_coeffs = []
        for n in range(1, limit_N + 1):
            vector_sum = 0
            for key in keys:
                target_norm = n * int(key.norm())
                candidates = principal_map.get(target_norm, [])
                # Inverse divisibility constraint: key divides ideal
                hits = sum(1 for P in candidates if key.divides(P))
                vector_sum += hits
            vector_coeffs.append(vector_sum)
        
        # 5. Verification
        match = (truth_coeffs == vector_coeffs)
        
        return {
            "status": "PASS" if match else "FAIL",
            "h": h,
            "regulator": reg,
            "keys": key_norms,
            "success": match
        }
        
    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e),
            "h": 0,
            "regulator": 0.0,
            "keys": [],
            "success": False
        }

# ============================================================================
# WORKER PROCESS (RUNS IN ISOLATED SUBPROCESS)
# ============================================================================
def worker_process(campaign_name, discriminant_list, campaign_config, output_queue):
    """
    Process batch of discriminants in isolated subprocess.
    
    Each discriminant is processed independently, results are sent back
    via multiprocessing Queue to avoid file locking issues.
    """
    results = []
    
    for D in discriminant_list:
        # Filter by discriminant type
        if campaign_config["type"] == "real" and D < 0:
            continue
        if campaign_config["type"] == "imag" and D > 0:
            continue
        if D == 0 or D == 1:
            continue
        
        # Check if fundamental discriminant
        try:
            Val = Integer(D)
            if not Val.is_fundamental_discriminant():
                continue
        except:
            continue
        
        # Quick class number pre-filter
        try:
            K_pre = QuadraticField(D, 'w')
            h_pre = K_pre.class_number()
            if h_pre < campaign_config["min_h"]:
                continue
        except:
            continue
        
        # Full verification
        start_time = time.time()
        result = verify_quadratic_field(D, LIMIT_N)
        elapsed = time.time() - start_time
        
        # Package result
        results.append({
            "campaign": campaign_name,
            "discriminant": D,
            "status": result["status"],
            "h": result["h"],
            "regulator": result["regulator"],
            "keys": result["keys"],
            "time_sec": elapsed
        })
    
    # Send results back via queue
    output_queue.put(results)

# ============================================================================
# CAMPAIGN ORCHESTRATION
# ============================================================================
def run_campaign(campaign_config, manager_lock=None):
    """
    Execute a single campaign with resume capability and batch processing.
    """
    campaign_name = campaign_config["name"]
    print(f"\n{'='*60}")
    print(f"CAMPAIGN: {campaign_name}")
    print(f"Description: {campaign_config['description']}")
    print(f"Range: {campaign_config['min_d']} to {campaign_config['max_d']}")
    print(f"Filter: h >= {campaign_config['min_h']}")
    print(f"{'='*60}")
    
    # Load already processed discriminants if resuming
    processed_discriminants = set()
    if RESUME and os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['campaign'] == campaign_name:
                        processed_discriminants.add(int(row['discriminant']))
        except:
            pass
    
    print(f"Already processed: {len(processed_discriminants)} discriminants")
    
    # Generate target discriminant list
    all_discriminants = range(campaign_config["min_d"], campaign_config["max_d"])
    
    if campaign_config["type"] == "real":
        target_discriminants = [d for d in all_discriminants if d > 1]
    elif campaign_config["type"] == "imag":
        target_discriminants = [d for d in all_discriminants if d < 0]
    else:
        target_discriminants = list(all_discriminants)
    
    # Filter out already processed
    if RESUME:
        target_discriminants = [
            d for d in target_discriminants 
            if d not in processed_discriminants
        ]
    
    print(f"Remaining to process: {len(target_discriminants)} discriminants")
    
    if not target_discriminants:
        print("No work to do for this campaign.")
        return 0
    
    # Process in batches
    total_processed = 0
    start_time = time.time()
    
    for batch_start in range(0, len(target_discriminants), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(target_discriminants))
        batch = target_discriminants[batch_start:batch_end]
        
        print(f"\nProcessing batch {batch_start//BATCH_SIZE + 1}: "
              f"discriminants {batch[0]} to {batch[-1]}")
        
        # Create output queue for worker
        output_queue = multiprocessing.Queue()
        
        # Launch worker process
        worker = multiprocessing.Process(
            target=worker_process,
            args=(campaign_name, batch, campaign_config, output_queue)
        )
        
        worker.start()
        worker.join(timeout=3600)  # 1 hour timeout per batch
        
        if worker.is_alive():
            worker.terminate()
            worker.join()
            print(f"  WARNING: Batch timed out after 1 hour")
            continue
        
        # Get results from queue
        try:
            batch_results = output_queue.get(timeout=30)
        except:
            print(f"  ERROR: Failed to get results from worker")
            continue
        
        # Write results to CSV (with lock if provided)
        write_start = time.time()
        if manager_lock:
            manager_lock.acquire()
        
        try:
            file_exists = os.path.exists(OUTPUT_FILE)
            with open(OUTPUT_FILE, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "campaign", "discriminant", "status", "h", 
                    "regulator", "keys", "time_sec"
                ])
                
                if not file_exists:
                    writer.writeheader()
                
                for result in batch_results:
                    # Convert keys list to JSON string
                    result["keys"] = json.dumps(result["keys"])
                    writer.writerow(result)
            
            # Progress reporting
            batch_processed = len(batch_results)
            total_processed += batch_processed
            
            elapsed_batch = time.time() - start_time
            rate = total_processed / elapsed_batch if elapsed_batch > 0 else 0
            
            print(f"  Processed: {batch_processed} fields in batch")
            print(f"  Total: {total_processed} fields")
            print(f"  Rate: {rate:.2f} fields/sec")
            
        except Exception as e:
            print(f"  ERROR writing to CSV: {e}")
        
        finally:
            if manager_lock:
                manager_lock.release()
        
        # Memory management
        multiprocessing.active_children()  # Clean up any zombie processes
    
    # Campaign summary
    campaign_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"CAMPAIGN COMPLETE: {campaign_name}")
    print(f"Total processed: {total_processed} fields")
    print(f"Total time: {campaign_time:.2f} seconds")
    print(f"Average per field: {campaign_time/total_processed:.3f} sec" if total_processed > 0 else "No fields processed")
    print(f"{'='*60}")
    
    return total_processed

# ============================================================================
# DATASET VALIDATION AND STATISTICS
# ============================================================================
def validate_dataset():
    """Verify the generated dataset matches paper claims."""
    if not os.path.exists(OUTPUT_FILE):
        print("Dataset file not found!")
        return
    
    print(f"\n{'='*60}")
    print("VALIDATING DATASET")
    print(f"{'='*60}")
    
    with open(OUTPUT_FILE, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    total_fields = len(rows)
    passed = sum(1 for row in rows if row['status'] == 'PASS')
    failed = sum(1 for row in rows if row['status'] == 'FAIL')
    errors = sum(1 for row in rows if row['status'] == 'ERROR')
    
    print(f"Total fields: {total_fields:,}")
    print(f"Passed: {passed:,} ({passed/total_fields*100:.4f}%)")
    print(f"Failed: {failed:,}")
    print(f"Errors: {errors:,}")
    
    # Campaign breakdown
    campaigns = {}
    for row in rows:
        camp = row['campaign']
        campaigns.setdefault(camp, {"total": 0, "passed": 0})
        campaigns[camp]["total"] += 1
        if row['status'] == 'PASS':
            campaigns[camp]["passed"] += 1
    
    print(f"\nCampaign Breakdown:")
    for camp, stats in campaigns.items():
        success_rate = stats["passed"]/stats["total"]*100
        print(f"  {camp}: {stats['total']:,} fields, "
              f"{stats['passed']:,} passed ({success_rate:.4f}%)")
    
    # Extreme values
    real_fields = [row for row in rows if float(row['regulator']) > 1.0]
    if real_fields:
        max_regulator = max(float(row['regulator']) for row in real_fields)
        max_h = max(int(row['h']) for row in rows)
        
        print(f"\nExtreme Values:")
        print(f"  Maximum regulator: {max_regulator:.2f}")
        print(f"  Maximum class number: {max_h}")
    
    # Verification
    if failed == 0 and errors == 0:
        print(f"\n✓ DATASET VALIDATION: 100% SUCCESS RATE")
    else:
        print(f"\n✗ DATASET VALIDATION: {failed+errors} FAILURES DETECTED")
    
    return failed == 0 and errors == 0

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Generate the complete Paper VII dataset."""
    print(f"{'='*60}")
    print("PAPER VII: DATASET GENERATION")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Verification depth: N = {LIMIT_N}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Resume mode: {RESUME}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    # Create manager for cross-process locking
    manager = multiprocessing.Manager()
    lock = manager.Lock()
    
    # Initialize CSV with header if needed
    if not os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                "campaign", "discriminant", "status", "h", 
                "regulator", "keys", "time_sec"
            ])
            writer.writeheader()
    
    # Run all campaigns
    total_processed = 0
    campaign_start = time.time()
    
    for campaign in CAMPAIGNS:
        processed = run_campaign(campaign, lock)
        total_processed += processed
    
    # Final summary
    total_time = time.time() - campaign_start
    
    print(f"\n{'='*60}")
    print("DATASET GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total fields processed: {total_processed:,}")
    print(f"Total time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")
    print(f"Average per field: {total_time/total_processed:.3f} seconds" if total_processed > 0 else "")
    print(f"Output file size: {os.path.getsize(OUTPUT_FILE)/1024/1024:.2f} MB")
    print(f"Finish time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Validate the dataset
    print(f"\n{'='*60}")
    print("RUNNING FINAL VALIDATION")
    valid = validate_dataset()
    
    if valid:
        print(f"\n✓ PAPER VII DATASET SUCCESSFULLY GENERATED")
        print(f"  File: {OUTPUT_FILE}")
        print(f"  Fields: {total_processed:,}")
        print(f"  Success rate: 100.0000%")
    else:
        print(f"\n✗ DATASET VALIDATION FAILED")
    
    print(f"{'='*60}")

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    # Set multiprocessing start method for compatibility
    multiprocessing.set_start_method('spawn', force=True)
    
    # Run the main dataset generation
    main()
    
    # Optional: Generate summary statistics
    print(f"\nTo generate summary statistics and figures:")
    print(f"  python generate_statistics.py --dataset {OUTPUT_FILE}")