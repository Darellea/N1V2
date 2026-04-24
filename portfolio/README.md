# portfolio/

Multi-asset portfolio management, allocation, and hedging.

## Allowed imports
- `infrastructure/`, `execution/` (for position state)

## Files

| File | Purpose |
|------|---------|
| `manager.py` | Position tracking, rebalancing triggers, equity aggregation |
| `allocator.py` | `EqualWeightAllocator`, `MomentumAllocator`, `RiskParityAllocator` |
| `hedger.py` | Hedge signal generation based on portfolio exposure |
