#!/usr/bin/env bash

rm -rf tmp
mkdir -p tmp
python3 transcribe.py "https://www.youtube.com/watch?v=91M3kBMil6E" --force-asr
python3 translate.py --srt tmp/transcript.srt --target-lang French
python3 generate_audio.py --srt tmp/transcript-translated.srt --video-input tmp/original_video.mp4 --audio-input tmp/original_audio.wav --autoducking