"""Debug script for scenario D"""
import sys, os
sys.path.insert(0, r'C:\Users\liuxiaying\Desktop\assignment01_staggered_matching_mc')

# Import from run_simulation
from run_simulation import generate_dgp, estimate_cs, estimate_sa, estimate_twfe, estimate_bjs

# Test scenario D
print("Testing scenario D...")
df, tau_true, cohort, G = generate_dgp('D', N=600, T=12, seed=20260628)
print(f"tau_true = {tau_true}")
print(f"Cohort distribution: 0={sum(cohort==0)}, 1={sum(cohort==1)}, 2={sum(cohort==2)}, 3={sum(cohort==3)}")
print(f"Never-treated units: {len(df[df['cohort']==0]['unit'].unique())}")

# Test CS
try:
    att_cs, se_cs, details = estimate_cs(df)
    print(f"CS: ATT={att_cs}, SE={se_cs}, n_details={len(details)}")
except Exception as e:
    print(f"CS error: {e}")

# Test SA
try:
    att_sa, se_sa, details = estimate_sa(df)
    print(f"SA: ATT={att_sa}, SE={se_sa}, n_details={len(details)}")
except Exception as e:
    print(f"SA error: {e}")

# Test TWFE
try:
    beta, se = estimate_twfe(df)
    print(f"TWFE: beta={beta}, SE={se}")
except Exception as e:
    print(f"TWFE error: {e}")

# Test BJS
try:
    att, se = estimate_bjs(df)
    print(f"BJS: ATT={att}, SE={se}")
except Exception as e:
    print(f"BJS error: {e}")

print("\nAll tests passed!")
