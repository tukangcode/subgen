# Subgen di Android dengan Termux

## Mulai

Simpan arsip di Download. Di Termux jalankan `termux-setup-storage` sekali jika akses penyimpanan belum aktif. Beri izin Android dan tunggu sampai `~/storage/downloads` tersedia. Ekstrak di HOME agar kunci dan cache tetap berada di folder privat Termux.

```bash
cd ~
tar -xzf ~/storage/downloads/subgen-0.5.5-termux-portable.tar.gz
cd ~/subgen-0.5.5-termux
bash subgen.sh
```

Pilih **1** untuk Remote GPU atau **2** untuk CPU lokal. Setelah setup, buka lagi dengan `bash ~/subgen-0.5.5-termux/subgen.sh`. Pilihan terakhir diingat. Installer memakai internet. Arsip Android sudah berisi preset JSON. Untuk checkout Git yang masih memakai YAML, installer juga menyiapkan PyYAML bila perlu.

## Remote GPU dan bahasa Jepang

1. Pilih setup **1** untuk memasang Python dan FFmpeg. Tidak perlu mengompilasi Whisper di HP.
2. Buka `worker/Subgen_GPU_Worker.ipynb` dari paket ini di Colab. Pilih runtime GPU, jalankan kedua sel berurutan, lalu biarkan sel kedua berjalan. Agar bisa memilih notebook dari browser Android, salin dulu dengan `cp worker/Subgen_GPU_Worker.ipynb ~/storage/downloads/`.
3. Di TUI pilih **7 → 1**. Tempel Worker URL dan Auth token dari sel kedua. Token disembunyikan saat diketik. Pilih **7 → 2** untuk melihat status CUDA, perangkat dan engine. Jika sesi Colab berganti, masukkan ulang URL dan token.
4. Pilih **1** dari menu utama, lalu **1** untuk dialog Jepang, **2** untuk lagu Jepang atau **3** untuk deteksi bahasa percakapan. Pilih nomor file atau tempel path. Pilih model dan konfirmasi dengan **1**. Mode remote mengirim audio MP3 ke worker. Untuk lagu, mode ini meminta pemisahan vokal dan pemrosesan per bagian tanpa VAD.
5. Pilih **7 → 3** untuk mengatur penerjemah dan modelnya. **7 → 4** menguji satu kalimat Jepang lewat penyedia yang dipilih. Panggilan API dapat dikenai biaya. OpenCode perlu CLI tersendiri.
6. Pilih **8** lalu **1** untuk mengirim teks subtitle ke penerjemah. Menu ini menyimpan SRT bahasa Indonesia dan SRT tiga baris berisi Jepang, romaji, dan Indonesia. Periksa nama dan bacaan kanji di editor. Jika satu kanji terpisah akibat jeda VAD dan audio mendukung penggabungan, periksa perkiraan waktu awal yang ditandai di menu **3** dengan perintah `qa`. Gunakan **6** untuk melanjutkan pekerjaan yang tersimpan.

## Lokal dan ekspor

- Jalankan `bash subgen.sh --local` untuk membangun whisper.cpp di HP. Jika build kehabisan RAM, coba `SUBGEN_BUILD_JOBS=1 bash subgen.sh --local`. Pilih tiny untuk uji awal atau base jika cukup memori. Model diunduh saat pertama dipakai. Transkripsi dapat berjalan offline sesudahnya. Terjemahan API memerlukan koneksi ke penyedia.
- **7 → 5** mengganti engine yang sudah tersedia. **9** membuka opsi lanjutan. Mode lagu lokal menggunakan filter FFmpeg. Fitur pemisahan vokal neural dan VAD otomatis tersedia melalui worker yang mendukungnya.
- Hasil masuk ke `Download/Subgen` bila dapat ditulis. Jika tidak, periksa `output/` di folder aplikasi. Pilih **4 → 7** untuk mengganti tujuan. Cache dan token tersimpan lokal di `_runtime/`. Token disimpan tanpa enkripsi. Jangan bagikan folder ini.
- Di **3**, ketik nomor untuk melihat satu subtitle, `e 1` untuk mengedit, `t 1` untuk waktu, `sp 1` untuk membagi, `mg 1` untuk menggabungkan, `u` untuk membatalkan dan `s` untuk menyimpan. **4** mengekspor ulang hasil edit. Pilih **5 → 1** untuk membuang audio cache sambil menyimpan teks.
- Opsional, buka studio web lokal dengan `bash termux/launch_gui.sh` setelah setup. Pengaturan engine di browser terpisah dari TUI.
