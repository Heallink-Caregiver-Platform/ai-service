"""
Kosakata ekstensif untuk generator dataset sintetis Caregiver-Aware Triage.

Frasa dikelompokkan per indikator kerentanan sosial supaya label bisa
diturunkan otomatis dari kombinasi frasa yang dipilih (lihat
generate_triage_data.py).
"""

FORGET_PHRASES = [
    # Versi standar & naratif
    "mengaku sering lupa minum obat",
    "lupa jadwal kontrol sebelumnya",
    "tidak ingat aturan pakai obat",
    "sering keliru waktu minum obat",
    "bingung saat ditanya obat yang diminum",
    "mengaku jarang minum obat sesuai jadwal",
    "tidak hafal nama obat yang sedang dikonsumsi",
    "obat di rumah sering tersisa banyak",
    "lupa kapan terakhir kali periksa ke puskesmas",
    "pasien tidak tahu obat warna apa yang diminum pagi",
    "sering terlewat jadwal minum obat malam",
    "mengaku minum obat hanya kalau terasa sakit saja",
    
    # Versi singkatan khas catatan medis & typo wajar
    "pasien srg lupa jadwal mnm obat",
    "kdg lupa minum obat",
    "tdk ingat dosis obat",
    "sering kelewatan jam minum obat",
    "lupa bawa buku kontrol",
    "pasien ga inget nama obatnya",
    "srg ketuker minum obatnya",
    "ngaku obat srg sisa krn lupa",
    "lupa aturan pke obat",
    "obat yg kmarin sisa byk",
    "tdk hafal dosis",
]

ALONE_PHRASES = [
    # Versi standar & naratif
    "datang sendiri ke Puskesmas",
    "datang tanpa pendamping",
    "tidak ada keluarga yang menemani hari ini",
    "mengaku keluarga sedang sibuk bekerja",
    "pasien datang sebatang kara",
    "berangkat sendiri naik angkutan umum",
    "datang jalan kaki sendirian",
    "tidak ada yang mengantar dari rumah",
    "anak-anaknya merantau semua",
    "tinggal sendiri jadi periksa sendiri",
    
    # Versi singkatan khas catatan medis & typo wajar
    "dtg sendiri",
    "dtg tdk diantar klg",
    "dtg tnpa pendamping",
    "klg tdk bisa menemani",
    "berangkat sdr",
    "dtg sendiri naik ojek",
    "tdk ada klg yg dampingi",
    "dtg sndirian",
    "pasien dtg sdr",
    "tnpa klg",
]

ACCOMPANIED_PHRASES = [
    # Versi standar & naratif
    "datang didampingi anak",
    "datang bersama pasangan",
    "diantar oleh cucu",
    "datang bersama menantu",
    "diantar oleh tetangga",
    "didampingi oleh kader puskesmas",
    "datang bersama anak perempuan",
    "diantar oleh pihak keluarga",
    "suami ikut mendampingi saat periksa",
    "didampingi pengasuh",
    
    # Versi singkatan khas catatan medis & typo wajar
    "dtg diantar anak",
    "didampingi klg",
    "dtg dgn suami/istri",
    "diantar kerabat",
    "dtg bsama klg",
    "diantar tetangga",
    "ditemani anak pr",
    "dtg dngn cucu",
    "dianter kader",
    "didampingi suami",
]

CALM_COMM_PHRASES = [
    # Versi standar & naratif
    "bicara agak pelan dan sulit mendengar",
    "tampak kesulitan fokus saat dijelaskan",
    "perlu penjelasan diulang beberapa kali",
    "sedikit kesulitan memahami instruksi",
    "pendengaran kurang jelas, perlu bicara keras",
    "pasien tampak bingung dengan penjelasan",
    "merespon agak lambat saat ditanya",
    "sering meminta perawat mengulang perkataan",
    "kurang nyambung saat diajak bicara",
    "tampak ada penurunan daya ingat ringan",
    "perlu waktu ekstra untuk merespon pertanyaan",
    "komunikasi harus dilakukan perlahan dan jelas",
    
    # Versi singkatan khas catatan medis & typo wajar
    "pasien agak budeg",
    "loading agak lama",
    "hrus dijelaskan pelan2",
    "komunikasi krg lancar krn pendengaran",
    "hrs ngomong keras",
    "kdg ga nyambung klo ditanya",
    "respon lambat",
    "tampak pikun ringan",
    "kurang fokus",
    "minta diulang trs penjelasannya",
    "pendengaran (-) harus diulang2",
]

NEUTRAL_PHRASES = [
    # Versi standar & naratif
    "kondisi umum baik",
    "komunikasi lancar",
    "kooperatif dan mengingat riwayat pengobatan",
    "tidak ada catatan khusus",
    "anamnesis berjalan lancar",
    "pasien memahami instruksi dengan baik",
    "tanya jawab kooperatif",
    "pasien mandiri dan aktif bertanya",
    "kesadaran compos mentis, komunikasi baik",
    "dapat menjelaskan keluhan dengan runut",
    
    # Versi singkatan khas catatan medis & typo wajar
    "KU baik",
    "komunikasi kooperatif",
    "tdk ada keluhan sosial",
    "paham instruksi",
    "tny jwb lancar",
    "pasien kooperatif",
    "CM, respon baik",
    "komunikasi aman",
    "bisa jwb pertanyaan dgn baik",
    "mandiri tdk ada kendala",
]