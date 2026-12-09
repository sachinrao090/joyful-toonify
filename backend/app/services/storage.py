import io
import boto3
from botocore.client import Config
from botocore.exceptions import ClientError
from PIL import Image, ImageOps

from backend.app.core.config import settings


class MediaStorage:
    """S3 / MinIO object storage wrapper with EXIF stripping and 24-hour TTL."""

    def __init__(self) -> None:
        self.bucket = settings.S3_BUCKET
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT,
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET_KEY,
            region_name=settings.S3_REGION,
            config=Config(signature_version="s3v4"),
        )

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

        try:
            self.client.put_bucket_lifecycle_configuration(
                Bucket=self.bucket,
                LifecycleConfiguration={
                    "Rules": [
                        {
                            "ID": "expire-after-24h",
                            "Status": "Enabled",
                            "Filter": {"Prefix": ""},
                            "Expiration": {"Days": 1},
                        }
                    ]
                },
            )
        except ClientError:
            pass

    @staticmethod
    def sanitize_image_bytes(raw_bytes: bytes) -> bytes:
        """Validates image integrity, applies EXIF orientation, and strips EXIF metadata."""
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def upload_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type
        )
        return key

    def upload_file(self, key: str, local_path: str, content_type: str) -> str:
        with open(local_path, "rb") as f:
            self.client.put_object(
                Bucket=self.bucket, Key=key, Body=f, ContentType=content_type
            )
        return key

    def download_bytes(self, key: str) -> bytes:
        obj = self.client.get_object(Bucket=self.bucket, Key=key)
        return obj["Body"].read()

    def presigned_url(self, key: str | None, expires_sec: int = 86400) -> str | None:
        if not key:
            return None
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_sec,
        )


storage = MediaStorage()