-- Gold: model-ready table (features + label), only customers active before cutoff
select f.*, l.churned
from {{ ref('customer_features') }} f
join {{ ref('churn_labels') }} l using (customer_id)
where f.frequency_total > 0
