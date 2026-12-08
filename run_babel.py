"""BABEL CLI: Daily 3-Pillar Diagnosis & Walk-Forward Verification for NQ=F."""
from __future__ import annotations

import argparse
from babel.data import load_nq_data
from babel.engine import run_babel_walkforward


def print_live_report(live: dict, max_lev: float, cb_enabled: bool) -> None:
    print("\n" + "=" * 86)
    print(f"  BABEL (Behavioral Adaptive Bayesian Experience Ledger) — LIVE REPORT ({live['date']})")
    print("=" * 86)
    print(f"  NQ=F Close         : {live['close']:,.1f}")
    print(f"  Pillar 1 (Point)   : {live['p1_state']} (N={live['p1_n']}) -> +10d E[r]={live['p1_mu']*100:+.2f}% (Win {live['p1_win']*100:.1f}%)")
    print(f"  Pillar 2 (Story)   : {live['p2_story']} (N={live['p2_n']}) -> +10d E[r]={live['p2_mu']*100:+.2f}% "
          f"[Up {live['p2_up']*100:.1f}% | Rng {live['p2_rng']*100:.1f}% | Dn {live['p2_dn']*100:.1f}%]")
    print(f"  Pillar 3 (52W FRVP): {live['p3_frvp']} (N={live['p3_n']}) -> +10d E[r]={live['p3_mu']*100:+.2f}% "
          f"| VAL={live['frvp52_val']:,.0f} / POC={live['frvp52_poc']:,.0f} / VAH={live['frvp52_vah']:,.0f}")
    print(f"  Circuit Breaker    : {live['cb_count']}/5 structural breaks ({'ENABLED' if cb_enabled else 'MONITOR ONLY'})")
    print("-" * 86)
    print(f"  Fused +10d E[r]    : {live['fused_mu']*100:+.2f}% (t-stat={live['fused_t']:+.2f})")
    print(f"  Recommended Pos    : {live['recommended_pos']:.2f}x (Cap 0..{max_lev:.1f}x | Execute at Next Open)")
    print("=" * 86 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="BABEL: NQ=F Daily Online Bayesian Trading System")
    ap.add_argument("--refresh", action="store_true", help="Fetch latest NQ=F bars via yfinance")
    ap.add_argument("--backtest", action="store_true", help="Run 20Y / 16.8Y / 10Y walk-forward report")
    ap.add_argument("--max-lev", type=float, default=3.0, help="Max leverage cap (default: 3.0; conservative: 2.0)")
    ap.add_argument("--circuit-breaker", action="store_true", help="Enable 4/5 simultaneous collapse emergency flat")
    args = ap.parse_args()

    df = load_nq_data(refresh=args.refresh)
    weights = (1 / 3, 1 / 3, 1 / 3) if args.max_lev <= 2.0 else (0.4, 0.4, 0.2)

    if args.backtest:
        print("\n" + "=" * 104)
        print(f"  BABEL WALK-FORWARD SUMMARY (NQ=F ONLY | Cap 0..{args.max_lev:.1f}x | CB={args.circuit_breaker})")
        print("=" * 104)
        for lbl, sd in [
            ("20Y   (2007-01-03 .. Latest)", "2007-01-03"),
            ("16.8Y (2010-02-11 .. Latest)", "2010-02-11"),
            ("10Y   (2016-12-01 .. Latest)", "2016-12-01"),
        ]:
            r = run_babel_walkforward(df, eval_start=sd, weights=weights, max_lev=args.max_lev, use_circuit_breaker=args.circuit_breaker)
            print(f"  {lbl} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                  f"Sh:{r['sharpe']:.2f} | Cal:{r['calmar']:.2f} | Tr:{r['trades']:4d} | Mkt:{r['in_mkt_pct']:4.1f}%")
            if sd == "2007-01-03":
                live_ref = r["live"]
        print_live_report(live_ref, args.max_lev, args.circuit_breaker)
    else:
        r = run_babel_walkforward(df, eval_start="2007-01-03", weights=weights, max_lev=args.max_lev, use_circuit_breaker=args.circuit_breaker)
        print_live_report(r["live"], args.max_lev, args.circuit_breaker)


if __name__ == "__main__":
    main()
