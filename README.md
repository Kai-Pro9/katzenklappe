# 🐈 Katzenklappe mit Videoerkennung

Ein Raspberry Pi mit Kamera schaut vor die Katzenklappe und gibt sie **nur frei**, wenn

* eine **eurer beiden Katzen** sicher erkannt wurde, **und**
* sie **keine Beute** (Maus, Vogel, sonstiges Getier) im Maul hat.

Fremde Katzen und Katzen mit Beute kommen nicht rein. Freigegeben wird über ein
Relais, das die Stromversorgung der Klappe schaltet.

```
Kamera ──► YOLO: "Katze?" ──► Identität: katze1 / katze2 / fremd ──┐
                    │                                               ├─► Entscheidung ──► Relais
                    └────────► Beute: beute / keine_beute ──────────┘
```

## So entscheidet das System

| Situation | Klappe |
|---|---|
| Keine Katze im Bild | zu |
| Eigene Katze, in **3 Bildern innerhalb von 2 s** sicher erkannt (≥ 85 %), kein Beute-Verdacht | **offen**, 8 s lang (verlängert sich, solange die Katze zu sehen ist) |
| Beute erkannt (≥ 50 %) | **sofort zu + 5 min Sperre** |
| Beute unklar (20–50 %) | bleibt zu |
| Fremde Katze | sofort zu, auch wenn eine eigene daneben steht |
| Erkennung unsicher | zu |
| Programm stürzt ab / Pi aus / Kamera weg | zu (Relais fällt ab) |

Im Zweifel bleibt die Klappe also **zu**. Alle Werte stehen in `config.yaml`.

---

## 1. Hardware

| Teil | Empfehlung |
|---|---|
| Rechner | Raspberry Pi 5 (4 GB), ein Pi 4 geht auch, ist aber etwa halb so schnell |
| Kamera | Raspberry Pi Camera Module 3 **NoIR** (Weitwinkel) + **IR-Strahler 850 nm**, damit es nachts funktioniert |
| Relais | 1-Kanal-Relaismodul 5 V mit Optokoppler oder ein Solid-State-Relais |
| Gehäuse | wetterfest; Kamera **außen**, auf Kopfhöhe der Katze, 0,5–1,5 m vor der Klappe |

**Kamera montieren:** Die Kamera sollte die Katze von vorn und etwas von oben
sehen, wenn sie **auf die Klappe zuläuft**. Nur so ist das Maul gut zu erkennen.
Gegenlicht vermeiden.

### ⚠️ Vorher unbedingt prüfen: Ist die Klappe ohne Strom wirklich zu?

Das ganze Konzept geht davon aus: **Klappe stromlos = verriegelt**.

* ✅ Klappen mit einem Elektromagnet- oder Hubmagnet-Riegel, der **nur unter Strom öffnet**: passt direkt.
* ❌ Viele Mikrochip-Klappen (z. B. mit Motorriegel) **bleiben stromlos in der letzten Stellung**.
  Steht der Riegel zufällig offen, wenn das Relais den Strom abschaltet, ist die Klappe offen.
  So eine Klappe muss man anders anbinden, etwa über einen eigenen Riegel oder den Taster der Klappe.

Einfacher Test: Batterien oder Netzteil abziehen, während die Klappe gesperrt ist **und** einmal,
während sie gerade offen ist. Danach von außen drücken.

### Verdrahtung

```
Raspberry Pi                 Relaismodul
  Pin 2  (5V)   ───────────►  VCC
  Pin 6  (GND)  ───────────►  GND
  Pin 11 (GPIO17) ─────────►  IN

Netzteil der Klappe (+) ──► COM ─┐
                                 │  Relais
Katzenklappe (+)  ◄────────── NO ┘   (NO = Schließer: stromlos offen → Klappe ohne Strom)
Netzteil (−) ──────────────────────► Katzenklappe (−)
```

* Immer den **Schließer (NO)** nehmen. Dann ist die Klappe stromlos, wenn der Pi aus ist.
* Nur die **Kleinspannung** der Klappe schalten (Batterie oder Steckernetzteil), **keine 230 V**.
* Schaltet dein Relaismodul bei LOW, setze `active_high: false` in `config.yaml`.

---

## 2. Software auf dem Pi installieren

Raspberry Pi OS (64 bit, Bookworm oder neuer):

```bash
sudo apt update && sudo apt install -y python3-picamera2 python3-gpiozero python3-venv
cd ~ && git clone <dein-repo> katzenklappe   # oder Ordner per scp kopieren
cd katzenklappe
python3 -m venv --system-site-packages .venv   # system-site-packages wegen picamera2/gpiozero
. .venv/bin/activate
pip install -r requirements.txt

python tools/relay_test.py --pin 17      # Relais klickt 3x → Klappe testen
python tools/train.py detektor           # Katzen-Detektor für den Pi exportieren
```

---

## 3. Modelle trainieren (der wichtigste Teil)

Es werden zwei kleine Bildklassifikatoren trainiert. Grundlage dafür sind **eure** Bilder.

### 3a. Bilder sammeln (1–2 Wochen)

```bash
python tools/collect.py
```

Das Skript speichert jeden Katzen-Ausschnitt nach `data/unsortiert/<datum>/`.
Die Klappe wird dabei **nicht** angesteuert. Lass es tags und nachts laufen.

### 3b. Einsortieren

Ordnernamen = Klassennamen. Die Katzennamen kannst du frei wählen, musst sie dann
aber auch in `config.yaml` unter `cats.allowed` eintragen.

```
data/
├── identitaet/
│   ├── katze1/        ← z.B. "minka": nur Bilder dieser Katze
│   ├── katze2/        ← z.B. "felix"
│   └── fremd/         ← fremde Katzen (Nachbarskatzen + Internetbilder)
└── beute/
    ├── beute/         ← Katze MIT Maus/Vogel/Eidechse/... im Maul
    └── keine_beute/   ← Katze ohne Beute (einfach viele normale Bilder)
```

**Wie viele Bilder?** Ab etwa 200 pro Klasse wird es brauchbar, 500 und mehr ist gut.
Tag- und Nachtbilder (IR) gehören in **dieselben** Klassen.

**Woher kommen Beute- und Fremdkatzen-Bilder?** Eigene Beute-Fotos gibt es zum Glück selten:

* Im Netz nach „cat with mouse in mouth“ oder „cat with bird“ suchen. Für Training eignen sich offene
  Datensätze, z. B. auf Roboflow Universe („cat prey“) oder Kaggle.
* Für „fremd“: Oxford-IIIT-Pet-Datensatz (Katzenrassen) und Fotos von Nachbarskatzen.
  Fremde Katzen, die **ähnlich aussehen** wie eure, sind besonders wertvoll.
* Am wertvollsten sind echte Aufnahmen von **eurer** Kamera. Jede Beute-Situation, die
  in `events/` oder `data/unsortiert/` auftaucht, deshalb **sofort** in `beute/` einsortieren
  und neu trainieren. Das Modell wird mit der Zeit deutlich besser.

### 3c. Trainieren

Training läuft am schnellsten auf einem PC mit NVIDIA-Grafikkarte oder in Google Colab.
Auf dem Pi geht es auch, dauert aber Stunden.

```bash
python tools/train.py identitaet
python tools/train.py beute
```

Die fertigen Modelle landen in `models/identitaet_ncnn_model` und `models/beute_ncnn_model`.
Wer auf dem PC trainiert hat, kopiert diese Ordner auf den Pi.
In der Ausgabe auf **top1_acc** achten: Bei der Identität sollte der Wert über 0,97 liegen.

---

## 4. Testen, dann scharf schalten

```bash
# Erst trocken laufen lassen: Relais wird NICHT geschaltet, nur geloggt
python -m katzenklappe.main --dummy-relay

# Mit einem aufgenommenen Video testen
python -m katzenklappe.main --dummy-relay --source testvideo.mp4
```

In `events/` liegen Schnappschüsse mit Rahmen und Werten für jedes Ereignis:
geöffnet, Beute erkannt, fremde Katze. Damit siehst du, ob die Schwellen passen.

Läuft das sauber, wird das Programm als Dienst eingerichtet und startet dann automatisch:

```bash
sudo cp systemd/katzenklappe.service /etc/systemd/system/
# ggf. User/Pfade in der Datei anpassen
sudo systemctl enable --now katzenklappe
journalctl -u katzenklappe -f    # Log ansehen
```

### Feinjustierung (`config.yaml` → `decision`)

| Problem | Stellschraube |
|---|---|
| Eigene Katze kommt zu oft nicht rein | `min_identity_conf` senken (z.B. 0.75), mehr Trainingsbilder |
| Fremde Katze kam rein | `min_identity_conf` erhöhen, `frames_required` erhöhen, mehr „fremd“-Bilder |
| Fehlalarm Beute | `prey_block_threshold` erhöhen, mehr `keine_beute`-Bilder |
| Beute übersehen | `prey_block_threshold` / `prey_clear_threshold` senken |
| Klappe schließt, während die Katze noch durchgeht | `open_duration_s` erhöhen |

**Kontinuierlich besser werden:** Mit `collect_crops: true` speichert das System im
Betrieb weiter Ausschnitte. Der Dateiname enthält Erkennung und Sicherheit,
z. B. `..._katze1_0.91_b0.03.jpg`. Ab und zu Fehlerkennungen einsortieren und neu trainieren.

---

## Grenzen (ehrlich gesagt)

* **Kein 100-%-Schutz.** Eine kleine Maus, die komplett im Maul verschwindet, oder eine
  Katze, die seitlich hereinhuscht, kann durchrutschen. Die Einstellungen sind deshalb
  absichtlich vorsichtig gewählt: lieber einmal zu viel gesperrt.
* **Getrennte Richtungen:** Die meisten Klappen sperren beim Abschalten beide Richtungen.
  Lässt sich der Riegel deiner Klappe nur für „rein“ ansteuern, können die Katzen
  immer raus. Das ist der Idealfall.
* Die Katze kann aus der Sperre nicht „lernen“, aber manche Katzen legen die Beute vor der Klappe ab.
  Das ist ein bekannter Nebeneffekt.

## Projektstruktur

```
katzenklappe/
├── config.yaml              Einstellungen
├── katzenklappe/
│   ├── main.py              Hauptschleife (Kamera → Erkennung → Relais)
│   ├── detector.py          YOLO + Identitäts- und Beute-Klassifikator
│   ├── decision.py          Entscheidungslogik (fail-safe, getestet)
│   ├── camera.py            Pi-Kamera / USB / RTSP / Videodatei
│   └── relay.py             GPIO-Relais / Dummy
├── tools/
│   ├── collect.py           Trainingsbilder sammeln
│   ├── train.py             Modelle trainieren + für den Pi exportieren
│   └── relay_test.py        Relais von Hand testen
├── tests/test_decision.py   python -m pytest
└── systemd/katzenklappe.service
```
