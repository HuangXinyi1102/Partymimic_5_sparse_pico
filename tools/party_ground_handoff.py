"""Offline controls for the ground-contact versus standing comparison."""
from party_hoist_sim import trial
if __name__ == '__main__':
    for gate in ('standing','touch','half','loaded'):
        trial('ground_'+gate,3,gate=gate)
    # Give the cable extra travel to rule out stopping payout too soon.
    trial('ground_long',3,gate='standing',extra=.65,lower=13.)
