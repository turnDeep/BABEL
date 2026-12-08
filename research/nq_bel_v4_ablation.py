"""Component ablation of Anti-Fakeout filters on NQ-BEL v3 (20Y / 16.8Y / 10Y)."""
from __future__ import annotations

import pathlib
import sys

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
sys.path.insert(0, str(SCRATCH))
import verify_ihs_ob_resistance as vh
import nq_bayesian_ledger_verify as bel1
import nq_bel_v3_zone_verify as bel3
import nq_bel_v4_antifakeout_verify as bel4


def main():
    df = vh.load_latest_nq()
    st_v3_bin, st_v3_tri, vol20 = bel3.extract_mtf_zone_states(df)
    st_v4_bin, st_v4_tri, _ = bel4.extract_antifakeout_states(df, latch_days=5)

    for lbl, sd in [
        ('20Y (2007..2026)', '2007-01-03'),
        ('16.8Y (2010..2026)', '2010-02-11'),
        ('10Y (2016..2026)', '2016-12-01'),
    ]:
        print(f'\n=== {lbl} | Kelly 0..3.0x ===')
        for name, r in [
            ('[v3] Base (deadband=0.25, confirm=1)',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=3.0, hysteresis=0.25)),
            ('[v3 + Deadband=0.60 only] (即時エントリー/撤退)',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=3.0, hysteresis=0.60)),
            ('[v3 + Deadband=1.00 only] (大変化のみ売買)',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=3.0, hysteresis=1.00)),
            ('[v4 States + confirm=1, deadband=0.60] (遅延なし)',
             bel4.simulate_antifakeout(df, st_v4_bin, sd, mode='kelly', max_lev=3.0, confirm_days=1, deadband=0.60)),
            ('[v4 States + confirm=2, deadband=0.60] (2日待ち)',
             bel4.simulate_antifakeout(df, st_v4_bin, sd, mode='kelly', max_lev=3.0, confirm_days=2, deadband=0.60)),
        ]:
            print(f"  {name:50s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | "
                  f"MaxDD:{r['mdd']:5.1f}% | Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d}")


if __name__ == '__main__':
    main()
