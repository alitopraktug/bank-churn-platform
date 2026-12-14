# Retention Playbook (fictional bank, internal)

## Purpose
This playbook defines which retention action the CRM team takes for each churn risk band produced by the churn model. Actions are triggered weekly from gold.churn_scores.

## High risk customers
Customers with churn probability of 0.5 or higher. A relationship manager calls the customer within 3 business days. Affluent and private customers get a personal call from their dedicated relationship manager and may be offered a fee waiver on account maintenance for 12 months. Mass segment customers receive a targeted mobile campaign with a cashback offer of up to 500 TRY on card spend.

## Medium risk customers
Customers with churn probability between 0.2 and 0.5. They receive an automated mobile push notification and an email offering the Bonus Plus card upgrade or a salary account transfer incentive. No phone call is made.

## Low risk customers
Customers below 0.2 receive no special action; they stay in regular cross-sell campaigns.

## Discount and approval limits
A branch manager can approve fee waivers and discounts up to 1,000 TRY per customer per year. Anything above 1,000 TRY requires approval from the regional retention lead. Interest rate exceptions on deposits always need treasury approval.

## Measuring success
Every campaign uses a 10 percent random control group that receives no action. Success is measured as the churn rate difference between treatment and control after 3 months, converted to retained balance in TRY.
