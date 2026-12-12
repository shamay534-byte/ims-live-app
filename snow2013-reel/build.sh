#!/bin/bash
# Builds reel.mp4 (1080x1920, 30fps). Optional News 10 clips: news10/route1.mp4, news10/rescue.mp4
set -e
cd "$(dirname "$0")"
python3 captions.py >/dev/null
node overlays.js
D=$(python3 -c "import json;print(json.load(open('timeline.json'))['duration'])")
NEWS=""; NF=""; IDX=4; CHAIN="[g]"
for slot in $(python3 -c "import json,os;[print(f\"{s['file']},{s['start']},{s['end']},{s.get('ss',0)}\") for s in json.load(open('timeline.json'))['news10_slots'] if os.path.exists(s['file'])]"); do
  IFS=, read f a b ss <<<"$slot"
  NEWS="$NEWS -ss $ss -i $f"
  # archive clip: blurred fill + sharp 4:3 picture in the middle, starts at slot start
  NF="$NF;[$IDX:v]setpts=PTS-STARTPTS+$a/TB,split[n${IDX}a][n${IDX}b];[n${IDX}a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=30:2,eq=brightness=-0.15[n${IDX}bg];[n${IDX}b]scale=1080:-2[n${IDX}fg];[n${IDX}bg][n${IDX}fg]overlay=0:(H-h)/2-80[n${IDX}];${CHAIN}[n${IDX}]overlay=0:0:enable='between(t,$a,$b)':eof_action=pass[c$IDX]"
  CHAIN="[c$IDX]"; IDX=$((IDX+1))
done
python3 frames.py | ffmpeg -y -v warning -stats \
  -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - \
  -f concat -safe 0 -i overlays/list.txt \
  -i narration.mp3 -i music.mp3 $NEWS \
  -filter_complex "\
[0:v]eq=contrast=1.07:saturation=0.72:gamma=0.96,colorbalance=rs=-0.04:bs=0.07:rm=-0.02:bm=0.04:rh=0.02:bh=0.03,vignette=angle=PI/4.6,noise=alls=8:allf=t+u,format=rgb24[g]$NF;\
${CHAIN}format=rgba[base];[1:v]fps=30,format=rgba[ov];[base][ov]overlay=0:0:shortest=0,fade=in:0:18,fade=out:st=$(python3 -c "print($D-1.2)"):d=1.2,format=yuv420p[v];\
[2:a]aresample=48000,asplit[vo][sc];[3:a]aresample=48000,volume=0.6[mu];[mu][sc]sidechaincompress=threshold=0.04:ratio=5:attack=30:release=600[duck];\
[duck][vo]amix=inputs=2:normalize=0:duration=longest,apad,atrim=0:$D,afade=t=out:st=$(python3 -c "print($D-2.5)"):d=2.5,loudnorm=I=-14:TP=-1.5:LRA=11[a]" \
  -map "[v]" -map "[a]" -t $D -c:v libx264 -preset medium -crf 19 -profile:v high -pix_fmt yuv420p -r 30 \
  -c:a aac -b:a 192k -ar 48000 -movflags +faststart reel.mp4
echo built reel.mp4
