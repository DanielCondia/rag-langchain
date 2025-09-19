import logging
import boto3
import os
from typing import List
from pathlib import Path
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



class S3DocumentService:
    def __init__(self, bucket_name: str = None, region: str = "us-east-1"):
        self.bucket_name = bucket_name or os.getenv("S3_BUCKET_NAME", "rag-documents-bucket-revo-chat-bot")
        self.region = region
        self.s3_client = boto3.client("s3", region_name=self.region)

    def _verify_bucket_exists(self) -> bool:
        """Verifica si el bucket existe y es accesible"""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} exists and is accessible")
            return True
        except ClientError as e:
            error_code = int(e.response['Error']['Code'])
            if error_code == 404:
                logger.error(f"Bucket {self.bucket_name} not found")
            elif error_code == 403:
                logger.error(f"Access denied to bucket {self.bucket_name}")
            else:
                logger.error(f"Error accessing bucket {self.bucket_name}: {e}")
            return False

    def list_pdf_files(self, prefix: str = 'documents/pdf/') -> List[str]:
        """Lista todos los archivos PDF en el bucket"""
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )

            pdf_files = []
            if 'Contents' in response:
                for obj in response['Contents']:
                    if obj['Key'].lower().endswith('.pdf'):
                        pdf_files.append(obj['Key'])

            logger.info(f"Found {len(pdf_files)} PDF files in bucket")
            return pdf_files

        except ClientError as e:
            logger.error(f"Error listing objects in bucket: {e}")
            return []

    def download_pdf_files(self, pdf_keys: List[str]) -> List[str]:
        """
        Descarga n cantidad de PDFs al directorio data
        Retorna lista de paths locales
        """

        local_paths = []
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        if not os.path.isdir(data_dir):
            os.makedirs(data_dir)

        for key in pdf_keys:
            try:
                # Crear nombre de archivo local
                filename = Path(key).name
                local_path = os.path.join(data_dir, filename)

                # Descargar archivo
                self.s3_client.download_file(
                    Bucket=self.bucket_name,
                    Key=key,
                    Filename=local_path
                )

                local_paths.append(local_path)
                logger.info(f"Downloaded {key} to {local_path}")

            except ClientError as e:
                logger.error(f"Error downloading {key}: {e}")
                continue

        logger.info(f"Successfully downloaded {len(local_paths)} PDF files to {data_dir}")
        return local_paths

    def get_pdf_files_for_processing(self) -> List[str]:
        """
        Método principal que obtiene PDFs listos para procesar
        """
        if not self._verify_bucket_exists():
            raise ConnectionError(f"Cannot access S3 bucket {self.bucket_name}")

        pdf_keys = self.list_pdf_files()
        if not pdf_keys:
            raise FileNotFoundError("No PDF files found in S3 bucket")

        return self.download_pdf_files(pdf_keys)