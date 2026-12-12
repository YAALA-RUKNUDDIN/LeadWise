# Synthetic data dictionary

[enquiries.csv](enquiries.csv) contains 2,000 unique open enquiries. One row represents
one student at one scoring instant. All values are simulated. The data contains no names,
contact information or customer records.

| Field | Type and meaning |
|---|---|
| enquiry_id | Synthetic LW identifier. Excluded from training |
| course | JEE, NEET, UPSC or CAT |
| source | Referral, Walk-in, Instagram or Website |
| location | Hyderabad, Pune, Chennai or Bengaluru. Filter only |
| age_minutes | Integer 0 to 2,880 since initial enquiry |
| response_time_minutes | Integer 0 to age, or blank if unanswered. Zero is immediate |
| follow_ups | Integer 0 to 4 after the first reply. At least 60 elapsed minutes per additional contact |
| joined | Binary target. 1 means joined in the next 30 days. Never sent as a feature |

## Simulation assumptions

The [generator](../leadwise/generate.py) uses NumPy's random generator with seed 42.
The values below are modelling choices for an exercise. They are not measured market statistics.

1. Sample course with probabilities 36/32/18/14%, source with 18/19/36/27% and city with
   40/20/15/25%, each in dictionary order. The draws are independent.
2. Sample ages uniformly between 1 and 2,880 minutes and replace about 12% with fresh arrivals.
   Simulate first reply delay from a right-skewed log-normal distribution with log mean ln(85)
   and log standard deviation 1.5. Walk-ins have zero delay. Fresh arrivals are captured
   before staff respond. Only show replies already made by the scoring instant.
3. Draw additional contacts from a Poisson distribution with mean elapsed time since
   reply divided by 900 minutes. Cap the count by time available and four contacts.
4. Build a hidden log-odds value from an intercept of 0.65, channel weights
   [1.55, 0.5, −1.15, −0.3] and course weights [0.35, 0.15, −0.5, −0.15].
   Subtract 0.39 × ln(1 + wait) and 0.45 × age / 2,880. Wait is the observed delay or
   age plus 85 for unanswered enquiries. Add 0.55 per contact through two contacts
   and subtract 0.38 per later contact. Add zero-mean normal noise with standard deviation 0.65.
5. Convert the hidden value with a sigmoid and draw a Bernoulli outcome. The same observed
   inputs can lead to different outcomes. Neither the hidden probability nor the noise is saved.

## Sanity checks on the included run

There are 798 joiners (39.9%), 345 unanswered enquiries and 1,655 observed replies.
The median observed delay is 43 minutes. Instagram accounts for 719 rows, website 519,
walk-in 389 and referral 373. Every row passes the same timeline rules as the API.

The simulation intentionally gives some channels higher enrolment likelihood. Walk-ins also
receive immediate replies, so those two predictors are correlated. The model may heavily
favour that combination. Neither the direction nor the magnitude of a simulated channel
effect should be used as a policy for a real institution.
