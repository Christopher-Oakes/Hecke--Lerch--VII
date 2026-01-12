import pandas as pd

df = pd.read_csv('paper_vii_MASTER_DATASET.csv')

print("="*60)
print("PAPER VII MASTER DATASET ANALYSIS")
print("="*60)

# Overall stats
total = len(df)
passed = len(df[df['status'] == 'PASS'])
print(f"\nTotal fields: {total:,}")
print(f"Success rate: {passed}/{total} ({100*passed/total:.4f}%)")

# By campaign
print("\nBY CAMPAIGN:")
for campaign in sorted(df['campaign'].unique()):
    camp = df[df['campaign'] == campaign]
    camp_pass = len(camp[camp['status'] == 'PASS'])
    print(f"\n{campaign}:")
    print(f"  Fields: {len(camp):,}")
    print(f"  Success: {camp_pass}/{len(camp)} ({100*camp_pass/len(camp):.2f}%)")
    print(f"  Discriminant range: [{camp['discriminant'].min()}, {camp['discriminant'].max()}]")
    print(f"  Class number: h ∈ [{camp['h'].min()}, {camp['h'].max()}], mean={camp['h'].mean():.2f}")
    
    if campaign.startswith('REAL') or campaign == 'BRIDGE':
        reg_data = camp[(camp['regulator'] > 0) & (camp['regulator'] < 10000)]
        if len(reg_data) > 0:
            print(f"  Regulator: R ∈ [{reg_data['regulator'].min():.2f}, {reg_data['regulator'].max():.2f}], median={reg_data['regulator'].median():.2f}")

# Real vs Imaginary
real = df[df['discriminant'] > 0]
imag = df[df['discriminant'] < 0]
print(f"\nREAL QUADRATIC: {len(real):,} fields")
print(f"IMAGINARY QUADRATIC: {len(imag):,} fields")

# Regulator statistics (crucial for your claim)
real_with_reg = real[(real['regulator'] > 0) & (real['regulator'] < 10000)]
print(f"\nREGULATOR STATISTICS ({len(real_with_reg):,} real quadratic fields):")
print(f"  Min: {real_with_reg['regulator'].min():.4f}")
print(f"  Median: {real_with_reg['regulator'].median():.4f}")
print(f"  Mean: {real_with_reg['regulator'].mean():.4f}")
print(f"  Max: {real_with_reg['regulator'].max():.4f}")
print(f"  Fields with R>100: {len(real_with_reg[real_with_reg['regulator']>100]):,}")
print(f"  Fields with R>500: {len(real_with_reg[real_with_reg['regulator']>500]):,}")

# Class number distribution
print(f"\nCLASS NUMBER DISTRIBUTION:")
print(f"  Max h: {df['h'].max()}")
print(f"  Fields with h=1: {len(df[df['h']==1]):,}")
print(f"  Fields with h>100: {len(df[df['h']>100]):,}")

# Compute time
total_time = df['time_sec'].sum()
print(f"\nCOMPUTATION:")
print(f"  Total time: {total_time/3600:.2f} CPU hours ({total_time/86400:.2f} days)")
print(f"  Average per field: {df['time_sec'].mean():.3f} seconds")

# Check the bridge campaign specifically
bridge = df[df['campaign'] == 'BRIDGE']
if len(bridge) > 0:
    print(f"\nBRIDGE CAMPAIGN (NEW):")
    print(f"  Coverage: D ∈ [20,001, 99,999]")
    print(f"  Fields tested: {len(bridge):,}")
    print(f"  Expected yield: ~79,999 discriminants × ~19% = ~15,000")
    print(f"  Actual yield: {len(bridge):,} ({100*len(bridge)/79999:.1f}%)")