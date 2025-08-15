#!/usr/bin/env bash

python3 transcribe.py "https://www.youtube.com/watch?v=91M3kBMil6E" --force-asr --txt --srt
python3 translate.py --txt out/transcript.txt --srt out/transcript.srt --target-lang Spanish
python3 generate_audio.py --txt out/transcript-translated.txt --srt out/transcript-translated.srt