-- Gold: point-in-time features. Only data BEFORE the cutoff is used (no leakage).
{% set cutoff = var('cutoff_date') %}
with obs as (
    select * from {{ ref('stg_transactions') }}
    where tx_date < date '{{ cutoff }}'
),
rfm as (
    select
        customer_id,
        date_diff('day', max(tx_date), date '{{ cutoff }}')          as recency_days,
        count(*)                                                     as frequency_total,
        sum(abs_amount_try)                                          as monetary_total,
        count(*) filter (where tx_date >= date '{{ cutoff }}' - interval 3 month) as tx_last_3m,
        count(*) filter (where tx_date <  date '{{ cutoff }}' - interval 3 month
                           and tx_date >= date '{{ cutoff }}' - interval 6 month) as tx_prev_3m,
        sum(abs_amount_try) filter (where tx_date >= date '{{ cutoff }}' - interval 3 month) as volume_last_3m,
        sum(abs_amount_try) filter (where tx_date <  date '{{ cutoff }}' - interval 3 month
                                      and tx_date >= date '{{ cutoff }}' - interval 6 month) as volume_prev_3m,
        avg(case when channel = 'mobile' then 1.0 else 0.0 end)      as mobile_share,
        count(distinct channel)                                      as n_channels,
        count(distinct tx_type)                                      as n_tx_types,
        sum(case when tx_type = 'salary' then 1 else 0 end)          as salary_tx_count
    from obs
    group by 1
),
monthly as (
    -- slope of monthly tx counts via window functions: is activity going down?
    select customer_id,
           regr_slope(tx_count, month_idx) as activity_slope
    from (
        select customer_id, tx_count,
               row_number() over (partition by customer_id order by tx_month) as month_idx
        from {{ ref('fct_monthly_activity') }}
        where tx_month < date '{{ cutoff }}'
    )
    group by 1
)
select
    c.customer_id,
    c.age, c.segment, c.city, c.tenure_months, c.n_products,
    c.has_salary_account::int as has_salary_account,
    c.monthly_income_try, c.complaints_last_6m,
    coalesce(r.recency_days, 999)       as recency_days,
    coalesce(r.frequency_total, 0)      as frequency_total,
    coalesce(r.monetary_total, 0)       as monetary_total,
    coalesce(r.tx_last_3m, 0)           as tx_last_3m,
    coalesce(r.tx_prev_3m, 0)           as tx_prev_3m,
    coalesce(r.tx_last_3m, 0) / greatest(coalesce(r.tx_prev_3m, 0), 1)::double  as tx_trend_ratio,
    coalesce(r.volume_last_3m, 0) / greatest(coalesce(r.volume_prev_3m, 0), 1)  as volume_trend_ratio,
    coalesce(r.mobile_share, 0)         as mobile_share,
    coalesce(r.n_channels, 0)           as n_channels,
    coalesce(r.n_tx_types, 0)           as n_tx_types,
    coalesce(r.salary_tx_count, 0)      as salary_tx_count,
    coalesce(m.activity_slope, 0)       as activity_slope
from {{ ref('dim_customer') }} c
left join rfm r using (customer_id)
left join monthly m using (customer_id)
