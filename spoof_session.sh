#!/usr/bin/env bash
# spoof_session.sh -- the whole spoofing test in one go. records room tone and the
# real drone, replays the drone through the speaker, then runs spoof_test.py.
# it waits for enter between steps so theres time to move the drone or the speaker.
#
#   ./spoof_session.sh

cd "$(dirname "$0")"
py=.venv/bin/python

step(){
	echo
	echo "== $1"
	read -rp "   press enter when ready "
}

step "1/4 room tone: no drone, keep it quiet (60s)"
$py record_clips.py room 60

step "2/4 real drone CLOSE: hover it 1-2 feet from the laptop (90s)"
$py record_clips.py real_drone 90

step "3/4 real drone FARTHER: hover it 4-6 feet away (90s)"
$py record_clips.py real_drone 90

echo
echo "   quick check, this should sound like your drone:"
afplay data/live/real_drone/take1_0010.wav

step "4/4 spoof: drone OFF, JBL connected and 1-2 feet from the laptop (about 6 min)"
$py replay_record.py JBL "MacBook Pro" 180 data/live/real_drone

echo
echo "== results"
$py spoof_test.py 2>&1 | grep -vi warn | grep -v 'stft(' | grep -v '  epoch' | tee demo_out/spoof_results.txt
