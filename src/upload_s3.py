from pathlib import Path
import os
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from dotenv import load_dotenv

load_dotenv()
REGION = os.getenv("AWS_REGION", "ap-south-1").strip()
BUCKET = os.environ["S3_BUCKET"].strip()
PREFIX = os.getenv("S3_PREFIX", "airline-intelligence").strip().strip("/")

def upload_file(s3, local_path: Path, key: str):
    print(f"Uploading {local_path} -> s3://{BUCKET}/{key}")
    s3.upload_file(str(local_path), BUCKET, key)
    print("Uploaded.")

def main():
    root = Path("data/processed")
    parquet_dir = root / "flight_punctuality"
    if not parquet_dir.exists():
        raise FileNotFoundError("Run python -m src.pipeline first.")
    s3 = boto3.client("s3", region_name=REGION)

    # Verify bucket access before uploading.
    s3.head_bucket(Bucket=BUCKET)
    for path in parquet_dir.glob("*.parquet"):
        upload_file(s3, path, f"{PREFIX}/silver/flight_punctuality/{path.name}")
    for name in ["quality_report.json", "flight_punctuality.csv"]:
        path = root / name
        if path.exists():
            upload_file(s3, path, f"{PREFIX}/reports/{name}")

if __name__ == "__main__":
    try:
        main()
    except NoCredentialsError:
        print(
            "AWS credentials not found. Run `aws configure` (or `aws configure sso` / "
            "`aws sso login`), or set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY "
            "(or AWS_PROFILE) before running python -m src.upload_s3."
        )
        raise SystemExit(1)
    except ClientError as exc:
        print("AWS error:", exc)
        raise
