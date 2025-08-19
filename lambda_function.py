import os
import subprocess
import json
import boto3
from pathlib import Path
from typing import Dict, Any

# AWS DynamoDB table for job tracking
DDB = boto3.resource("dynamodb").Table(os.environ["JOBS_TABLE"])

# Constants
TEMP_DIR = Path("/tmp")
TRANSCRIPT_FILE = TEMP_DIR / "transcript.srt"
TRANSLATED_FILE = TEMP_DIR / "transcript-translated.srt"
VIDEO_FILE = TEMP_DIR / "original_video.mp4"
AUDIO_FILE = TEMP_DIR / "original_audio.wav"
OUTPUT_VIDEO = TEMP_DIR / "output.mp4"
S3_BUCKET = "translation-job-output-angsam"


def upload_to_s3(local_file: Path, job_id: str) -> str:
    """Upload file to S3 bucket and return the S3 URL."""
    s3_client = boto3.client('s3')
    s3_key = f"{job_id}/output.mp4"
    
    try:
        s3_client.upload_file(str(local_file), S3_BUCKET, s3_key)
        s3_url = f"s3://{S3_BUCKET}/{s3_key}"
        return s3_url
        
    except Exception as e:
        raise RuntimeError(f"Failed to upload to S3: {str(e)}")


def run_transcription(youtube_link: str, force_asr: bool = False) -> str:
    """Run transcription on YouTube video."""
    args = [
        "python3", "transcribe.py",
        youtube_link,
        "--outdir", str(TEMP_DIR)
    ]

    if force_asr:
        args.append("--force-asr")

    result = subprocess.run(args, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Transcription failed: {result.stderr}")

    return result.stdout


def run_translation(target_language: str) -> str:
    """Run translation on the transcript."""
    args = [
        "python3", "translate.py",
        "--srt", str(TRANSCRIPT_FILE),
        "--target-lang", target_language
    ]

    result = subprocess.run(args, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Translation failed: {result.stderr}")

    return result.stdout


def run_generation() -> str:
    """Generate final video with translated audio."""
    args = [
        "python3", "generate_audio.py",
        "--srt", str(TRANSLATED_FILE),
        "--video-input", str(VIDEO_FILE),
        "--audio-input", str(AUDIO_FILE),
        "--autoducking",
        "--outdir", str(TEMP_DIR)
    ]

    result = subprocess.run(args, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"Audio generation failed: {result.stderr}")

    return result.stdout


def update_job_status(job_id: str, status: str) -> None:
    """Update job status in DynamoDB."""
    update_expression = "SET #s = :s"
    expression_values = {":s": status}
    expression_names = {"#s": "status"}

    DDB.update_item(
        Key={"job_id": job_id},
        UpdateExpression=update_expression,
        ExpressionAttributeNames=expression_names,
        ExpressionAttributeValues=expression_values
    )


def process_job(job_data: Dict[str, Any]) -> None:
    """Process a single translation job."""
    job_id = job_data["job_id"]
    youtube_link = job_data["youtube_link"]
    force_asr = job_data.get("force_asr", "N").upper() == "Y"
    target_language = job_data.get("target_language", "Spanish")  # Default to Spanish

    try:
        # Step 1: Transcription
        update_job_status(job_id, "transcribing")
        run_transcription(youtube_link, force_asr)

        # Step 2: Translation
        update_job_status(job_id, "translating")
        run_translation(target_language)

        # Step 3: Video generation
        update_job_status(job_id, "generating")
        run_generation()

        # Step 4: Upload to S3
        update_job_status(job_id, "uploading")
        s3_url = upload_to_s3(OUTPUT_VIDEO, job_id)
        print(f"Uploaded video to S3: {s3_url}")

        # Step 5: Complete
        update_job_status(job_id, "completed")

    except Exception as e:
        print(f"Failed to process record: {e}")
        update_job_status(job_id, "failed")
        raise


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """
    AWS Lambda handler for processing video translation jobs from SQS.
    
    Expected SQS message format:
    {
        "job_id": "unique-job-id",
        "youtube_link": "https://youtube.com/watch?v=...",
        "force_asr": "Y" or "N" (optional),
        "target_language": "Spanish" (optional)
    }
    """
    processed_count = 0
    failed_count = 0

    # Process each SQS record
    for record in event.get("Records", []):
        try:
            message_body = json.loads(record["body"])
            process_job(message_body)
            processed_count += 1
        except Exception as e:
            failed_count += 1
            print(f"Failed to process record: {e}")
            # Continue processing other records

    return {
        "statusCode": 200,
        "body": json.dumps({
            "message": "Batch processing completed",
            "processed": processed_count,
            "failed": failed_count
        })
    }
