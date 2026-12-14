# Airline Intelligence – Data Engineering Starter

## Source data facts
The supplied merged dataset contains 494,117 rows, covering 2025-08-01 through 2026-07-01, with 12 source columns:
`month, carrier, flight_number, origin, dest, flights, cancelled, diverted, on_time, late_30, arr_delay_mean, arr_delay_median`.

This is monthly aggregated route/flight-number data, not individual flight events. Use it for monthly route/airline analytics. Do not claim it supports per-flight prediction.

## 1. VS Code setup
1. Extract your downloaded monthly CSVs into `data/raw/`.
2. Open this project folder in VS Code.
3. Create a virtual environment:
   - Windows PowerShell: `py -m venv .venv`
   - Activate: `.venv\\Scripts\\Activate.ps1`
4. Install: `python -m pip install -r requirements.txt`
5. Create a local `.env` file and edit values. `.env` is ignored by Git; do not commit it.

## GitHub publishing
Local environment files, datasets and generated model artifacts are excluded by `.gitignore`. Only `.gitkeep` placeholders are intended to preserve empty data and model folders in GitHub. See [GITHUB_PUBLISHING.md](GITHUB_PUBLISHING.md) for a safe publishing checklist.

## 2. Run local ETL first
`python -m src.pipeline`

Outputs:
- `data/processed/flight_punctuality/part-00000.parquet`
- `data/processed/flight_punctuality.csv`
- `data/processed/quality_report.json`

## 3. AWS setup
- Create an AWS account and enable MFA on the root user.
- Create an IAM identity for development with least privilege; do not create root access keys.
- Configure AWS CLI credentials using `aws configure` (or AWS IAM Identity Center).
- Set region and bucket name in `.env`.
- Create a private S3 bucket in the same region. Use a globally unique name.
- Keep Block Public Access enabled, enable default encryption (SSE-S3), and enable bucket versioning if desired.
- Never commit `.env` or AWS credentials.

## 4. Create bucket (AWS CLI)
Choose a unique bucket name and substitute it below.

For `ap-south-1`:
`aws s3api create-bucket --bucket YOUR-UNIQUE-BUCKET-NAME --region ap-south-1 --create-bucket-configuration LocationConstraint=ap-south-1`

For `us-east-1`, omit `--create-bucket-configuration`:
`aws s3api create-bucket --bucket YOUR-UNIQUE-BUCKET-NAME --region us-east-1`

Then set `.env`:
`AWS_REGION=ap-south-1`
`S3_BUCKET=YOUR-UNIQUE-BUCKET-NAME`
`S3_PREFIX=airline-intelligence`

## 5. Upload processed files
`python -m src.upload_s3`

Expected S3 layout:
- `s3://BUCKET/airline-intelligence/silver/flight_punctuality/part-00000.parquet`
- `s3://BUCKET/airline-intelligence/reports/quality_report.json`
- `s3://BUCKET/airline-intelligence/reports/flight_punctuality.csv`

## 6. Validation
`aws s3 ls s3://YOUR-UNIQUE-BUCKET-NAME/airline-intelligence/ --recursive`

## Data quality notes
- Preserve the original CSVs as immutable raw data.
- The pipeline standardizes strings, parses month, validates counts and keys, removes duplicate business keys, derives rates and writes Parquet.
- Missing delay averages are retained; do not replace them with zero.
- Review `quality_report.json` and any rejected rows before production use.



airline-ai-copilot-s3 In

airline-ai-copilot-s3