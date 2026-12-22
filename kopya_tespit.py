# YOLOv8 ile Gercek Zamanli Sinav Kopya Tespit Sistemi
#
# Kurulum:  pip install ultralytics opencv-python
#
# Kullanim:
#   python kopya_tespit.py             -> webcam ile canli
#   python kopya_tespit.py video.mp4   -> telefonla cekilen videoyu isler
#
# Her iki durumda da sonuc "sonuc.mp4" olarak kaydedilir. Cikmak icin: q
# Ozel modeller (best.pt = kulaklik, best_saat.pt = akilli saat) bu dosyayla
# ayni klasordeyse otomatik kullanilir.

from ultralytics import YOLO
import cv2, time, os, sys

# 1) Hazir model: COCO ile egitilmis, 80 sinif (telefon, kitap, insan...)
model = YOLO("yolov8n.pt")

# 2) Transfer ogrenme ile egitilen ozel modeller
#    (dosya, ekranda yazacak ad, renk BGR, guven esigi)
#    Yanlis alarm olursa o modelin esigini artir (ornek 0.6 -> 0.75).
SAAT_AKTIF = False         # videoda saat yoksa False birak (saat modeli sac'i saat saniyor)
# Kulaklik modeli Roboflow'da 512x512'ye "germe" (stretch) ile hazirlanan fotograflarla egitildi.
# Ayni sekilde: kare once 512x512'ye gerilir, kutular sonra asil boyuta geri olceklenir.
GERME_BOYUT = 512
OZEL_MODELLER = [
    ("best.pt",      "KULAKLIK",    (255, 0, 255), 0.40),  # mor (Galaxy Buds modeli)
]
if SAAT_AKTIF:
    OZEL_MODELLER.append(("best_saat.pt", "AKILLI SAAT", (255, 200, 0), 0.75))
# Akilli saat goruntunun ust kismindaysa (sac/kafa bolgesi) sayilmaz.
SAAT_UST_SINIR = 0.35      # kutu merkezi goruntu yuksekliginin %35'inden asagida olmali
# Uyari icin nesne art arda en az bu kadar karede gorulmeli (anlik yanlis alarmi onler)
ARDISIK_KARE = 2
# Ozel model kutusu goruntunun bu oranindan buyukse yok sayilir (dev yanlis kutular)
MAX_KUTU_ORANI = 0.20
sayac = {}
ozeller = []
for dosya, ad, renk, esik in OZEL_MODELLER:
    if os.path.exists(dosya):
        ozeller.append((YOLO(dosya), ad, renk, esik))
    print(f"{ad} modeli ({dosya}):", "YUKLENDI" if os.path.exists(dosya) else "YOK")

# Hazir modelde kopya icin supheli sayilan siniflar
SUPHELI = {"cell phone": "TELEFON", "book": "KITAP/NOT"}
# Hazir modelde sadece bu siniflara bakilir (COCO: 0 kisi, 39 sise, 67 telefon, 73 kitap).
# Donut gibi alakasiz yanlis tespitler boylece hic gorunmez.
ILGILI_SINIFLAR = [0, 39, 67, 73]

# Kaynak: arguman verilirse video dosyasi, verilmezse webcam
kaynak = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(kaynak)
if not cap.isOpened():
    sys.exit(f"Kaynak acilamadi: {kaynak}")

video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
yazici = None
os.makedirs("kanitlar", exist_ok=True)
son_kayit = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    t = time.time()

    # --- Hazir model ---
    r = model(frame, conf=0.45, classes=ILGILI_SINIFLAR, verbose=False)[0]
    img = r.plot()
    isimler = [model.names[int(c)] for c in r.boxes.cls]
    # Telefon/kitap/sise kutulari: icine dusen "kulaklik" tespitleri yok sayilir
    # (kamera lensi, kitap kapagindaki yazi/resim, sise kapagi karismasi)
    telefon_kutulari = [b.xyxy[0].tolist() for b in r.boxes
                        if model.names[int(b.cls)] in ("cell phone", "book", "bottle")]
    uyarilar = {SUPHELI[n] for n in isimler if n in SUPHELI}
    if isimler.count("person") > 1:
        uyarilar.add("BIRDEN FAZLA KISI")

    # --- Ozel modeller (kulaklik, akilli saat) ---
    for ozel, ad, renk, esik in ozeller:
        H, W = frame.shape[:2]
        kare = cv2.resize(frame, (GERME_BOYUT, GERME_BOYUT))
        r2 = ozel(kare, conf=esik, imgsz=GERME_BOYUT, verbose=False)[0]
        for b in r2.boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            sx, sy = W / GERME_BOYUT, H / GERME_BOYUT
            x1, y1, x2, y2 = int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy)
            if (x2 - x1) * (y2 - y1) > MAX_KUTU_ORANI * W * H:
                continue   # kulaklik bu kadar buyuk olamaz
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if any(tx1 - 10 <= mx <= tx2 + 10 and ty1 - 10 <= my <= ty2 + 10
                   for tx1, ty1, tx2, ty2 in telefon_kutulari):
                continue   # telefon/kitap/sise ustunde: kulaklik degil
            if ad == "AKILLI SAAT" and (y1 + y2) / 2 < frame.shape[0] * SAAT_UST_SINIR:
                continue   # kafa/sac bolgesi: saat olamaz
            cv2.rectangle(img, (x1, y1), (x2, y2), renk, 3)
            cv2.putText(img, f"{ad} {float(b.conf):.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, renk, 2)
            uyarilar.add(ad)

    fps = 1 / (time.time() - t)

    # --- Ardisik kare kontrolu: tek karelik yanlis alarmlari ele ---
    for ad in list(sayac):
        if ad not in uyarilar:
            sayac[ad] = 0
    for ad in uyarilar:
        sayac[ad] = sayac.get(ad, 0) + 1
    uyarilar = {ad for ad in uyarilar if sayac[ad] >= ARDISIK_KARE}

    # --- Uyari ---
    if uyarilar:
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, h), (0, 0, 255), 10)
        cv2.putText(img, "KOPYA SUPHESI: " + ", ".join(sorted(uyarilar)),
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        if time.time() - son_kayit > 3:          # 3 sn'de bir kanit foto
            cv2.imwrite(f"kanitlar/kanit_{int(time.time()*1000)}.jpg", img)
            son_kayit = time.time()
    else:
        cv2.putText(img, "DURUM: TEMIZ", (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 3)

    cv2.putText(img, f"YOLOv8 | FPS: {fps:.1f}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # --- Sonuc videosunu kaydet ---
    if yazici is None:
        h, w = img.shape[:2]
        yazici = cv2.VideoWriter("sonuc.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                 video_fps, (w, h))
    yazici.write(img)

    cv2.imshow("YOLOv8 Kopya Tespit Sistemi", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if yazici:
    yazici.release()
cv2.destroyAllWindows()
print("Bitti. Sonuc videosu: sonuc.mp4 | Kanit fotolari: kanitlar/")
