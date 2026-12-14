-- Gold: fact table at customer x month grain
select
    customer_id,
    tx_month,
    count(*)                                              as tx_count,
    sum(abs_amount_try)                                   as volume_try,
    sum(case when is_outflow then abs_amount_try else 0 end) as outflow_try,
    sum(case when not is_outflow then amount_try else 0 end) as inflow_try,
    avg(case when channel = 'mobile' then 1.0 else 0.0 end)  as mobile_share,
    sum(case when tx_type = 'card_spend' then 1 else 0 end)  as card_tx_count,
    max(case when tx_type = 'salary' then 1 else 0 end)      as got_salary
from {{ ref('stg_transactions') }}
group by 1, 2
