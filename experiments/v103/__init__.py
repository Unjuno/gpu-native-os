"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-REGCARRY-GFNI-122BIT):
- 5th-Axis GF(2^8) Reed-Solomon Weighted Column Parity (Hardware GFNI _mm512_gf2p8mul_epi8)
- Register-Carry Tile Folding (_mm512_alignr_epi64) eliminating diagonal/anti-diagonal store-forwarding stalls
- Step 6 Nullspace-Projected GF(2^8) Reed-Solomon Solver shattering 4D octagonal & nullity-2 2-cores
- Contention-Aware AUTO-OMP-v2 + 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate
"""
