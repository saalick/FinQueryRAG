"""
Generate sample financial research PDFs for FinQueryRAG (placeholder content).
Run from project root: python scripts/generate_sample_pdfs.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = PROJECT_ROOT / "data" / "papers"

CONTENT = [
    (
        "trading_strategies_overview.pdf",
        [
            "Trading Strategies Overview",
            "",
            "This document summarizes common quantitative trading strategies used in equity markets.",
            "",
            "1. Momentum Strategies",
            "Momentum strategies buy assets that have performed well recently and sell those that have performed poorly. Key metrics include 12-month momentum and short-term reversal. Backtests typically use formation and holding periods of 1–12 months.",
            "",
            "2. Mean Reversion",
            "Mean reversion strategies assume prices tend to revert to a long-term average. Indicators include Bollinger Bands, RSI, and distance from moving averages. Position sizing is critical to manage drawdowns during extended trends.",
            "",
            "3. Factor Models",
            "Multi-factor models combine value, momentum, quality, and low volatility. Portfolio construction often uses optimization (e.g., mean-variance) or equal weighting within factor quintiles.",
        ],
    ),
    (
        "risk_management_basics.pdf",
        [
            "Risk Management in Quantitative Trading",
            "",
            "Effective risk management is essential for sustainable returns.",
            "",
            "Position Sizing: Limit exposure per position (e.g., 2% of portfolio risk per trade). Use volatility-based sizing such as ATR or standard deviation of returns.",
            "",
            "Drawdown Control: Set maximum drawdown limits and reduce exposure when approaching thresholds. Consider correlation across strategies to avoid concentration risk.",
            "",
            "Leverage: Use leverage sparingly. Margin and financing costs can erode alpha. Stress test portfolios under historical crisis scenarios.",
        ],
    ),
    (
        "backtest_methodology.pdf",
        [
            "Backtest Methodology Best Practices",
            "",
            "Backtests must be conducted with care to avoid overfitting and survivorship bias.",
            "",
            "Data: Use point-in-time data where possible. Include delisted names and account for corporate actions. Avoid look-ahead bias in features.",
            "",
            "Costs: Model transaction costs, slippage, and financing. Use conservative assumptions for live trading.",
            "",
            "Out-of-Sample: Reserve a holdout period for final evaluation. Walk-forward or rolling-window validation can improve robustness.",
        ],
    ),
]


def main() -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, lines in CONTENT:
        path = PAPERS_DIR / filename
        c = canvas.Canvas(str(path), pagesize=letter)
        width, height = letter
        y = height - 72
        for line in lines:
            if y < 72:
                c.showPage()
                y = height - 72
            c.drawString(72, y, line[:90])
            y -= 14
        c.save()
        print(f"Wrote {path}")
    print("Done. Sample PDFs are in data/papers/")


if __name__ == "__main__":
    main()
