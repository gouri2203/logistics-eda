# Logistics EDA: USAID SCMS Delivery History

Exploratory analysis of shipment size, freight cost, transport mode and delivery timing.

## Data
USAID Supply Chain Management System (SCMS) delivery history: 10,324 order lines of health commodities.
This copy was taken from the public GitHub mirror `ajitnarsupalli7/supply-chain-eda`; the original publisher is USAID.

## Run
    pip install pandas numpy matplotlib seaborn
    python logistics_eda.py SCMS_Delivery_History_Dataset.csv

Figures are saved to `figs/` and summary tables are printed.

## Caveats
- Only about 60% of order lines have a numeric freight cost.
- Most direct-drop shipments arrive exactly on the scheduled date, so their on-time rate is doubtful.
- The analysis is descriptive; mode differences are not causal.
