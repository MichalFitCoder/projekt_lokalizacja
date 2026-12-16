#!/bin/bash
echo "Pobieram podglądy i wyniki z serwera..."
rsync -avz -e "ssh -i ~/.ssh/id_pw_gpu" \
  w_lokalizacja_pojazdow@10.44.26.16:/home/w_lokalizacja_pojazdow/gogacz_korczykowski/podglad_* \
  ./wyniki_z_serwera/ 2>/dev/null || true

rsync -avz --include="*/" --include="*.jpg" --include="*.png" --include="*.json" --exclude="*" \
  -e "ssh -i ~/.ssh/id_pw_gpu" \
  w_lokalizacja_pojazdow@10.44.26.16:/home/w_lokalizacja_pojazdow/gogacz_korczykowski/yolo_dev/runs/ \
  ./wyniki_z_serwera/runs/ 2>/dev/null || true
echo "Gotowe! Sprawdź folder wyniki_z_serwera."
