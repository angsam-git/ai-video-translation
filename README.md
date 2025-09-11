# AI Video Translation Service

Demo showcasing functionality with a basic UI: https://www.youtube.com/watch?v=EeUdjfYkc38

A service that automatically transcribes, translates, and regenerates videos with translated audio overlays. The service creates multilingual content from YouTube videos or uploaded media. This repository contains the translation engine piece. Below is a simplistic severless architecture diagram used for a small deployment.

![Translation Architecture](resources/translation-diagram.png)

## Architecture

The service uses a serverless, event-driven architecture:

1. **API Gateway** - RESTful endpoints for job management
2. **AWS Lambda** - Video processing pipeline (created from container image, see Dockerfile)
3. **SQS** - Asynchronous job queuing
4. **DynamoDB** - Job status and metadata storage
5. **S3** - Storage for the translated videos

When a video that has already been translated before is found in S3, the translation pipeline is skipped and the video is immediately retrieved. This path provides a very quick (<500ms) translated video response for a user.

## API Endpoints

### Submit Translation Job
```http
POST /submitJob
Content-Type: application/json

{
  "youtube_link": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
  "target_language": "Spanish",
  "force_asr": false
}
```

**Response:**
```json
{
  "job_id": "job-12345-67890",
  "status": "submitted",
  "message": "Job queued for processing"
}
```

### Get Translation Status
```http
GET /pollStatus/{job_id}
```

**Response:**
```json
{
  "job_id": "job-12345-67890",
  "status": "completed",
  "created_at": "2025-08-19T10:30:00Z",
  "completed_at": "2025-08-19T10:33:45Z"
}
```

### Download Translated Video
```http
GET /getTranslatedVideo/{job_id}
```

**Response:**
```json
{
  "job_id": "job-12345-67890",
  "download_url": "https://s3.amazonaws.com/translation-output/job-12345-67890/output.mp4",
}
```

## Processing Pipeline

1. **Transcription** (`transcribe.py`)
   - Downloads video from YouTube using yt-dlp
   - Extracts audio track with ffmpeg
   - Transcribes speech using Whisper (faster-whisper)
   - Outputs: `transcript.srt`, `original_video.mp4`, `original_audio.wav`

2. **Translation** (`translate.py`)
   - Translates SRT subtitles using OpenAI GPT models
   - Preserves timing and formatting
   - Outputs: `transcript-translated.srt`

3. **Translated Video Generation** (`generate_video.py`)
   - Generates translated speech using OpenAI TTS
   - Applies auto-ducking to original audio
   - Overlays translated audio onto video
   - Outputs: `output.mp4`

4. **Upload & Delivery**
   - Uploads final video to S3
   - Updates job status to "completed"
   - Provides secure download URL

## Local Development

### Prerequisites
- Python 3.11+
- ffmpeg installed
- OpenAI API key

### Setup
```bash
# Clone repository
git clone https://github.com/angsam-git/ai-video-translation.git
cd ai-video-translation

# Install dependencies
pip install -r requirements.txt
```

### Run transcription
```bash
python3 transcribe.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --force-asr
```
### Run translation
```bash
python3 translate.py --srt tmp/transcript.srt --target-lang French
```
### Run video generation
```bash
python3 generate_video.py --srt tmp/transcript-translated.srt \
  --video-input tmp/original_video.mp4 \
  --audio-input tmp/original_audio.wav \
  --autoducking
```

## Supported Languages

The service supports translation to 100+ languages including:
- Spanish (es)
- French (fr)
- German (de)
- Italian (it)
- Portuguese (pt)
- Russian (ru)
- Japanese (ja)
- Korean (ko)
- Mandarin (zh) 
- Arabic (ar)
- Hindi (hi)

### Dependencies
- `openai` - GPT/TTS API access
- `faster-whisper` - Speech transcription
- `yt-dlp` - YouTube video download
- `pydub` - Audio processing
- `tiktoken` - Token counting
- `boto3` - AWS SDK

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This software is provided strictly for personal or educational use. It is NOT hosted anywhere in compliance with YouTube's Terms of Service. Users are responsible for ensuring their use of this software adheres to local laws and platform policies.
