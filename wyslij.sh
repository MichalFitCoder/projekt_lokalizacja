#!/bin/bash
echo "Wysyłam skrypty na serwer..."
rsync -avz -e "ssh -i ~/.ssh/id_pw_gpu" \
  ./skrypty/ \
  w_lokalizacja_pojazdow@10.44.26.16:/home/w_lokalizacja_pojazdow/gogacz_korczykowski/yolo_dev/
echo "Gotowe! Pliki na serwerze."
