# Project time units

- Use weeks for analysis and feature engineering: reference clocks, aggregation windows, recency, prediction horizons, and cart expiry.
- Use the canonical weekly contract: 104 weeks total, 52 weeks before/after, and 4/8/13-week feature windows. Derive days or seconds only for timestamp arithmetic.
- Preserve raw event timestamps. Do not silently relabel day-based features or rescale fitted model inputs; update feature versions, consumers, and compatibility handling together.
- Follow the domain-specific instructions in nested `AGENTS.md` files.
