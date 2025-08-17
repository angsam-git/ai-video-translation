#!/usr/bin/env bash

rm -rf out
mkdir -p out
python3 transcribe.py "https://www.youtube.com/watch?v=91M3kBMil6E" --force-asr
python3 translate.py --srt out/transcript.srt --target-lang Spanish
python3 generate_audio.py --srt out/transcript-translated.srt