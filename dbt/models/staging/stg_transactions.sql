-- Silver: one row per transaction, de-duplicated in bronze, typed here
select
    tx_id::bigint                         as tx_id,
    customer_id::bigint                   as customer_id,
    tx_date::date                         as tx_date,
    date_trunc('month', tx_date::date)    as tx_month,
    amount_try::double                    as amount_try,
    abs(amount_try::double)               as abs_amount_try,
    channel,
    tx_type,
    amount_try < 0                        as is_outflow
from {{ source('bronze', 'transactions') }}
