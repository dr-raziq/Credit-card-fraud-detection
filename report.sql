CREATE TABLE bands (id INTEGER PRIMARY KEY, label TEXT, low INTEGER, high INTEGER);
INSERT INTO bands VALUES
 (1,'Under 10',0,1000), (2,'10 to <50',1000,5000),
 (3,'50 to <100',5000,10000), (4,'100 to <500',10000,50000),
 (5,'500+',50000,NULL);

CREATE VIEW summary AS
WITH grouped AS (
    SELECT t.seconds / 21600 AS slot, b.id, COUNT(*) AS volume,
           SUM(t.fraud) AS cases, SUM(t.cents) AS total,
           SUM(t.cents * t.fraud) AS exposure, SUM(t.repeat) AS repeats,
           SUM(t.repeat * t.fraud) AS repeat_cases
    FROM transactions t JOIN bands b
      ON t.cents >= b.low AND (b.high IS NULL OR t.cents < b.high)
    GROUP BY slot, b.id
), periods AS (
    SELECT DISTINCT slot FROM grouped
)
SELECT printf('%02d-%02d h', p.slot*6, p.slot*6+6) AS period,
       b.id AS band_id, b.label AS band,
       COALESCE(g.volume,0) AS volume, COALESCE(g.cases,0) AS cases,
       COALESCE(g.total,0)/100.0 AS amount, COALESCE(g.exposure,0)/100.0 AS fraud_amount,
       COALESCE(g.repeats,0) AS repeats, COALESCE(g.repeat_cases,0) AS repeat_cases
FROM periods p CROSS JOIN bands b
LEFT JOIN grouped g ON g.slot=p.slot AND g.id=b.id;

CREATE VIEW priorities AS
WITH by_band AS (
    SELECT band, SUM(cases) AS cases, SUM(volume) AS volume,
           1.0*SUM(cases)/NULLIF(SUM(volume),0) AS rate,
           SUM(fraud_amount) AS exposure
    FROM summary GROUP BY band
), ranked AS (
    SELECT *, DENSE_RANK() OVER (ORDER BY exposure DESC) AS value_rank,
           exposure/NULLIF(SUM(exposure) OVER (),0) AS value_share
    FROM by_band
)
SELECT * FROM ranked
WHERE rate > (SELECT AVG(fraud) FROM transactions);