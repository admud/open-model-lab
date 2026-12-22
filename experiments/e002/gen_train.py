"""Generate E002 training examples. Labels are correct by construction.

python experiments/e002/gen_train.py --n 5000 --seed 3 --out train.jsonl

Training data is made a different way from the hand-written dev and holdout sets. Product names used
in either set are never generated, and near-duplicates of test messages are dropped.
"""
import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# (indonesian name, english name, canonical unit or None, typical unit price)
PRODUCTS = [
    ("kaos lengan panjang", "long sleeve tee", "pcs", 75000), ("kemeja kotak kotak", "plaid shirt", "pcs", 140000),
    ("celana chino", "chino pants", "pcs", 160000), ("jaket parasut", "windbreaker jacket", "pcs", 185000),
    ("rok span", "pencil skirt", "pcs", 95000), ("piyama satin", "satin pajamas", None, 130000),
    ("jilbab instan", "instant hijab", "pcs", 45000), ("peci hitam", "black cap", "pcs", 35000),
    ("sarung tenun", "woven sarong", "pcs", 120000), ("sandal gunung", "hiking sandals", None, 150000),
    ("sepatu kets putih", "white sneakers", None, 280000), ("kaus kaki bola", "football socks", None, 15000),
    ("tas ransel laptop", "laptop backpack", "pcs", 210000), ("dompet kulit", "leather purse", "pcs", 120000),
    ("jam dinding", "wall clock", "pcs", 65000), ("bantal leher", "neck pillow", "pcs", 40000),
    ("selimut bulu", "fleece blanket", "pcs", 110000), ("sprei motif", "patterned bedsheet", None, 175000),
    ("rak sepatu", "shoe rack", None, 135000), ("lampu belajar", "desk lamp", "pcs", 85000),
    ("panci presto", "pressure cooker", None, 320000), ("wajan anti lengket", "non-stick pan", None, 145000),
    ("pisau dapur", "kitchen knife", "pcs", 55000), ("toples kaca", "glass jar", "pcs", 25000),
    ("botol minum", "water bottle", "pcs", 35000), ("kotak bekal", "lunch box", "pcs", 45000),
    ("sendok garpu set", "cutlery set", None, 60000), ("termos air", "thermos", "pcs", 90000),
    ("beras merah", "brown rice", "kg", 22000), ("beras ketan", "glutinous rice", "kg", 20000),
    ("gula aren", "palm sugar", "kg", 40000), ("tepung terigu", "wheat flour", "kg", 13000),
    ("bawang putih", "garlic", "kg", 38000), ("cabe merah keriting", "red chilies", "kg", 45000),
    ("daging sapi", "beef", "kg", 135000), ("ayam fillet", "chicken fillet", "kg", 60000),
    ("udang kupas", "peeled shrimp", "kg", 120000), ("ikan tongkol", "tuna fish", "kg", 45000),
    ("minyak zaitun", "olive oil", "liter", 150000), ("kecap manis", "sweet soy sauce", None, 22000),
    ("saus sambal", "chili sauce", None, 18000), ("susu kental manis", "condensed milk", None, 12000),
    ("teh celup", "tea bags", "box", 9000), ("kopi robusta", "robusta coffee", "kg", 110000),
    ("keripik singkong", "cassava chips", "pack", 15000), ("kacang bawang", "garlic peanuts", "pack", 20000),
    ("abon sapi", "beef floss", "pack", 55000), ("rendang paru", "beef lung rendang", "pack", 65000),
    ("sambal roa", "roa chili paste", None, 45000), ("kue putu", "putu cake", "box", 30000),
    ("lapis surabaya", "surabaya layer cake", "box", 150000), ("klepon", "klepon", "box", 25000),
    ("martabak telur", "savory martabak", None, 45000), ("nasi kuning", "yellow rice", "box", 20000),
    ("bakso urat", "beef tendon meatballs", "pack", 60000), ("siomay ikan", "fish dumplings", "pack", 35000),
    ("es campur", "mixed ice dessert", None, 18000), ("jus mangga", "mango juice", None, 15000),
    ("kopi gula aren", "palm sugar coffee", None, 22000), ("roti gandum", "whole wheat bread", "pcs", 28000),
    ("croissant coklat", "chocolate croissant", "pcs", 25000), ("pizza mini", "mini pizza", "pcs", 20000),
    ("sabun mandi cair", "body wash", None, 35000), ("sampo anti ketombe", "anti-dandruff shampoo", None, 42000),
    ("pasta gigi", "toothpaste", "pcs", 15000), ("deterjen bubuk", "laundry powder", "kg", 28000),
    ("pewangi pakaian", "fabric softener", "liter", 25000), ("popok bayi", "baby diapers", "pack", 95000),
    ("tisu basah", "wet wipes", "pack", 18000), ("masker wajah", "face sheet mask", "box", 75000),
    ("lipstik matte", "matte lipstick", "pcs", 65000), ("sunscreen spf 50", "sunscreen spf 50", None, 85000),
    ("parfum isi ulang", "perfume refill", None, 50000), ("minyak telon", "telon oil", None, 30000),
    ("mouse wireless", "wireless mouse", "pcs", 95000), ("keyboard bluetooth", "bluetooth keyboard", "pcs", 250000),
    ("headset gaming", "gaming headset", "pcs", 320000), ("flashdisk 64gb", "64gb flash drive", "pcs", 90000),
    ("kabel hdmi", "hdmi cable", "pcs", 45000), ("lampu led 12 watt", "12 watt led bulb", "pcs", 30000),
    ("stop kontak", "power strip", "pcs", 55000), ("tripod hp", "phone tripod", "pcs", 75000),
    ("tempered glass", "tempered glass", "pcs", 25000), ("smartwatch", "smartwatch", None, 450000),
    ("printer bekas", "used printer", None, 900000), ("monitor 24 inch", "24 inch monitor", None, 1750000),
    ("hp android bekas", "used android phone", None, 1500000), ("kulkas mini", "mini fridge", None, 1350000),
    ("sepeda lipat", "folding bike", None, 2400000), ("kasur lantai", "floor mattress", None, 380000),
    ("pot bunga", "flower pot", "pcs", 20000), ("bibit cabe", "chili seedlings", None, 5000),
    ("tanah kompos", "compost soil", "kg", 8000), ("pakan kucing", "cat food", "kg", 55000),
    ("pasir kucing", "cat litter", "kg", 15000), ("akuarium kecil", "small aquarium", None, 175000),
    ("buku gambar", "sketchbook", "pcs", 12000), ("pensil warna", "colored pencils", "box", 40000),
    ("kertas hvs", "printer paper", "pack", 55000), ("map plastik", "plastic folders", "pcs", 3000),
    ("kain batik tulis", "hand-drawn batik cloth", "meter", 150000), ("kain linen", "linen fabric", "meter", 70000),
    ("benang rajut", "knitting yarn", "pcs", 18000), ("cat akrilik", "acrylic paint", "box", 60000),
    ("helm bogo", "retro helmet", None, 210000), ("jas hujan", "raincoat", None, 85000),
    ("oli motor", "motor oil", "liter", 55000), ("aki motor", "motorbike battery", None, 260000),
    ("bolu marmer", "marble cake", None, 90000), ("bika ambon", "bika ambon cake", None, 110000),
    ("cat kayu", "wood paint", None, 95000), ("sarden kaleng", "canned sardines", None, 14000),
    ("handuk kecil", "small towel", None, 25000), ("hampers lebaran", "eid gift hamper", None, 275000),
    ("bebek goreng", "fried duck", None, 85000), ("sayur kangkung", "water spinach", None, 5000),
    ("semen putih", "white cement", None, 75000), ("pupuk kandang", "manure fertilizer", None, 30000),
    ("mie yamin", "yamin noodles", None, 22000), ("soto ayam lamongan", "lamongan chicken soup", None, 25000),
    ("es teh lemon", "lemon iced tea", None, 8000), ("boba brown sugar", "brown sugar boba", None, 20000),
    ("lemari baju", "wardrobe", None, 1900000), ("ranjang besi", "iron bed frame", None, 2300000),
    ("tv led 43 inch", "43 inch tv", None, 3600000), ("motor listrik", "electric motorbike", None, 8500000),
    ("genset", "generator", None, 4200000), ("drone", "drone", None, 5400000),
    ("mesin jahit", "sewing machine", None, 1600000), ("sepeda gunung", "mountain bike", None, 3300000),
    ("sate kambing", "goat satay", None, 4000), ("telur bebek", "duck eggs", None, 4000),
]

CITIES = {
    "Jakarta": ["jakarta", "Jakarta", "jkt", "Jkt", "jaksel", "jakbar", "jaktim", "jakut", "jakpus", "Jakarta Selatan", "Jakarta Pusat"],
    "Surabaya": ["surabaya", "Surabaya", "sby", "Sby"], "Bandung": ["bandung", "Bandung", "bdg"],
    "Yogyakarta": ["jogja", "Jogja", "yogya", "Yogyakarta", "yogyakarta"], "Semarang": ["semarang", "Semarang", "smg"],
    "Medan": ["medan", "Medan", "mdn"], "Depok": ["depok", "Depok", "dpk"], "Bekasi": ["bekasi", "Bekasi", "Bekasi Timur", "Kota Bekasi"],
    "Bogor": ["bogor", "Bogor", "Kota Bogor"], "Tangerang": ["tangerang", "Tangerang", "Kota Tangerang"],
    "Makassar": ["makassar", "Makassar"], "Denpasar": ["denpasar", "Denpasar"], "Palembang": ["palembang", "Palembang"],
    "Malang": ["malang", "Malang", "Kota Malang"], "Solo": ["solo", "Solo"], "Pekanbaru": ["pekanbaru", "Pekanbaru"],
    "Padang": ["padang", "Padang"], "Pontianak": ["pontianak", "Pontianak"], "Balikpapan": ["balikpapan", "Balikpapan"],
    "Batam": ["batam", "Batam"], "Manado": ["manado", "Manado"], "Banjarmasin": ["banjarmasin", "Banjarmasin"],
    "Samarinda": ["samarinda", "Samarinda"], "Cirebon": ["cirebon", "Cirebon"], "Kediri": ["kediri", "Kediri"],
    "Jambi": ["jambi", "Jambi"], "Lampung": ["bandar lampung", "Bandar Lampung"], "Kupang": ["kupang", "Kupang"],
    "Ambon": ["ambon", "Ambon"], "Mataram": ["mataram", "Mataram"], "Purwokerto": ["purwokerto", "Purwokerto"],
    "Tasikmalaya": ["tasikmalaya", "Tasikmalaya", "tasik"], "Sidoarjo": ["sidoarjo", "Sidoarjo"], "Jember": ["jember", "Jember"],
}
CITY_LABEL = {"Lampung": "Bandar Lampung", "Tasikmalaya": "Tasikmalaya"}

PAY = {
    "cod": ["cod", "COD", "bayar di tempat", "bayar ditempat", "cod ya", "bayar pas barang sampai"],
    "transfer": ["transfer", "tf", "trf", "tf bca", "transfer BCA", "transfer mandiri", "tf BRI", "transfer BNI", "via transfer bank", "tf ke rek BSI"],
    "ewallet": ["gopay", "GoPay", "ovo", "OVO", "dana", "DANA", "shopeepay", "ShopeePay", "pakai e-wallet"],
}
PAY_EN = {
    "cod": ["COD", "cash on delivery", "pay on delivery", "I'll pay cash when it arrives"],
    "transfer": ["bank transfer", "transfer to BCA", "I'll transfer", "transfer Mandiri", "pay by transfer"],
    "ewallet": ["GoPay", "OVO", "DANA", "ShopeePay", "e-wallet"],
}
PAY_DISTRACT = ["kartu kredit", "qris", "paylater"]
PAY_DISTRACT_EN = ["credit card", "QRIS", "paylater"]

UNIT_WORDS = {  # canonical -> surface forms (id, en)
    "pcs": (["pcs", "pc", "biji", "buah"], ["pcs", "pieces", "pc"]),
    "kg": (["kg", "kilo"], ["kg", "kilos"]), "liter": (["liter", "ltr"], ["liters", "liter"]),
    "meter": (["meter", "m"], ["meters"]), "box": (["box", "kotak", "dus"], ["boxes", "box"]),
    "pack": (["pack", "bungkus", "pak"], ["packs", "pack"]), "lusin": (["lusin"], ["dozen"]),
}
COUNT_WORDS = [  # (pattern in name, indonesian counting word, english counting word); unit label is null for these
    (r"jus|es |kopi gula|sambal|kecap|saus|telon|parfum|sabun|sampo|sunscreen|susu", "botol", "bottles"),
    (r"martabak|es campur|nasi", "porsi", "portions"),
    (r"sandal|sepatu|kaus kaki|sneakers|socks", "pasang", "pairs"),
    (r"printer|monitor|hp |kulkas|sepeda|smartwatch|aki|helm|android|fridge|bike|battery|helmet", "unit", "units"),
    (r"piyama|sprei|sendok|pajamas|bedsheet|cutlery", "set", "sets"),
    (r"bolu|lapis|cake|tart|brownies|bika", "loyang", "trays"),
    (r"cat |sarden|biskuit kaleng|paint|sardine", "kaleng", "cans"),
    (r"kain|kertas|handuk|map |towel|paper|folder", "lembar", "sheets"),
    (r"bingkisan|hampers|parsel|gift", "paket", "hampers"),
    (r"bebek|ayam utuh|ikan bakar", "ekor", "whole"),
    (r"bayam|kangkung|sawi|daun", "ikat", "bunches"),
    (r"semen|pupuk|beras|tanah|pasir", "sak", "sacks"),
    (r"bakso|mie|soto|mi ", "mangkok", "bowls"),
    (r"es teh|kopi susu|teh manis|cokelat dingin|boba", "gelas", "cups"),
    (r"sate|cilok", "tusuk", "skewers"),
    (r"telur", "butir", "eggs"),
]


def count_word(name, lang):
    for pat, w_id, w_en in COUNT_WORDS:
        if re.search(pat, name):
            return w_en if lang == "en" else w_id
    return ""
NUM_ID = {1: "satu", 2: "dua", 3: "tiga", 4: "empat", 5: "lima", 6: "enam", 10: "sepuluh"}
NUM_EN = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 10: "ten"}
FOOD = r"keripik|kue|klepon|donat|bakso|siomay|dimsum|nasi|croissant|pizza|roti|kerupuk|martabak|mie|soto|sate|bebek|es |jus|kopi|boba|abon|rendang"
VARIANTS = [  # numbers that belong to the product name and must stay in it
    (r"keripik|kue|klepon|donat|bakso|siomay|croissant|pizza|roti|kerupuk|bolu", [" isi 6", " isi 10", " isi 12", " isi 20"]),
    (r"sabun|sampo|minyak|parfum|sambal|kecap|saus|susu|oli|pewangi|telon", [" 60ml", " 250ml", " 500ml", " 1000ml"]),
    (r"kopi|tepung|gula|pakan|deterjen|abon|teh celup", [" 100gr", " 250gr", " 500gr"]),
    (r"flashdisk|hp |monitor|mouse|keyboard|headset|smartwatch|tripod", [" 128gb", " v2", " gen 2", " 2024", " second", " ori"]),
    (r"kaos|kemeja|jaket", [" 30s", " 24s", " combed"]),
]
ATTRS = [  # descriptions said after the quantity; they are part of the name
    (r"kaos|kemeja|celana|jaket|rok|piyama|jilbab|sandal|tas|dompet|bantal|selimut|sprei|handuk|jas hujan|helm|botol|termos|lemari|kasur",
     ["warna {c}", "warna {c}", "motif garis", "motif daun", "bahan katun"],
     ["maroon", "putih", "abu tua", "hijau army", "cream", "pink", "biru muda"]),
    (r"keripik|kacang|siomay|bolu|klepon|es |jus|roti|martabak|popok|kue|croissant|pizza", ["rasa {c}"],
     ["original", "balado", "coklat", "pandan", "jagung bakar", "durian", "sapi panggang"]),
]
ASK_ID = [  # a question added to a real order: still an order
    "berapa {k}?", "brp ya?", "harganya brp {k}?", "jadinya berapa?", "total brp ya {k}?", "sekarang harganya berapa?", "kapan bisa dikirim?",
    "ongkirnya berapa?", "masih ada kan {k}?", "bisa dikirim besok?", "bisa sampai hari ini ga?", "ada promo ga {k}?", "sampainya berapa lama?"]
ASK_EN = ["how much is it?", "what's the total?", "how much with shipping?", "when will it arrive?", "is it in stock?",
          "can you send it today?", "any discount?"]
NOTES_ID = ["sambal dipisah", "extra pedas", "level 3", "tanpa es", "es nya dikit", "jangan pake bawang", "kuahnya dipisah",
            "extra sambal", "pedas sedang", "bungkus terpisah", "ga pake sayur", "gulanya dikit"]
NOTES_EN = ["extra spicy", "no ice", "sauce on the side", "less sugar", "no onions"]
TAILS_ID = ["gofood aja", "pakai grab", "ambil sendiri ke toko", "buat besok", "nanti sore", "pagi ya", "sebelum jam 5",
            "jangan lupa bonusnya", "fast respon ya", "gosend aja", "packing yg rapi", "buat kado", "ditunggu ya", "shopeefood",
            "cepet ya", "lewat grabexpress"]
TAILS_EN = ["pickup tomorrow", "via gojek", "before 5pm", "no rush", "gift wrap please", "grab delivery is fine"]
SIZES = ["ukuran M", "ukuran XL", "size 40", "uk 38", "size L", "ukuran 30x40"]

NON_ORDERS_ID = [
    "{g}masih ready ga {k}?", "{g}{k}, {p} nya ready warna apa aja?", "brp ongkir ke {c} {k}?", "bisa {pay} ga {k} kalau ke {c}?",
    "{k} barangku kok belum sampe ya", "makasih {k}, paketnya udah nyampe", "{g}harga {p} brp ya {k}?", "{k} bisa nego ga?",
    "toko {k} di {c} ya? bisa ambil langsung?", "{k} kalau {pay} ada biaya tambahan?", "nanti aku kabarin lagi ya {k}",
    "{g}mau tanya, {p} ada garansinya?", "{k}, resinya tolong dikirim ya", "{p} nya ori atau kw {k}?", "ok {k} siap, ditunggu",
    "minimal order berapa {k}?", "{g}{p} {n} brp {k}?", "harga {n} {p} jadi berapa ya?", "kalau ambil {n} {p} bisa kurang ga {k}?",
    "{p} yg {m} masih ada {k}?", "{g}yg {m} itu garansinya berapa lama?", "ongkir {n} kg ke {c} brp {k}?", "stok {p} tinggal berapa {k}?",
    "pesenanku {n} {p} udah dikirim blm?", "td sy udah {pay} {m} ya {k}", "kok yg dateng cuma {n} {k}?", "cancel aja {k} yg tadi", "{k} bisa kirim ke {c} pakai sicepat?", "maaf {k} ga jadi order dulu",
]
NON_ORDERS_EN = [
    "Is the {p} still available?", "How much is shipping to {c}?", "Do you accept {pay}?", "My package hasn't arrived yet.",
    "Thanks, got it!", "What colours does the {p} come in?", "Can I get a discount?", "Is your shop in {c}?",
    "What's the price for {n} {p}?", "Is there a discount if I get {n}?", "Do you still have the {m} {p}?", "How long is shipping to {c}?",
    "Where is my order of {n} {p}?", "I only received {n}, one is missing.", "I sent {m} this morning, did you get it?",
    "Sorry, I'll order next week instead.", "Does the {p} come with a warranty?",
]
GREET_ID = ["", "", "halo ", "Halo kak, ", "permisi, ", "assalamualaikum, ", "pagi kak, ", "kak ", "gan, ", "min, ", "sis ", "bun, "]
KAK = ["kak", "kak", "gan", "min", "sis", "bun", "mas", "mbak", "bu", "pak"]
ORDER_ID = ["mau order", "pesan", "pesen", "order", "sy pesan", "saya mau pesan", "ambil", "aku mau", "mau beli", "jadi ambil", "orderan:", "pesanan saya:"]
ORDER_EN = ["I'd like to order", "Order:", "I want", "Please send", "I'll take", "Ordering", "Can I get", "I'd like"]
SLANG = [(r"\byang\b", "yg"), (r"\bsaya\b", "sy"), (r"\bsama\b", "sm"), (r"\bberapa\b", "brp"), (r"\bkirim\b", "krm"),
         (r"\btidak\b", "ga"), (r"\bkalau\b", "kl"), (r"\bsudah\b", "udh"), (r"\bdengan\b", "dgn")]


def money(rng, v, lang):
    if v >= 1_000_000 and v % 10_000 == 0:
        jt = v / 1_000_000
        s = f"{jt:g}"
        return rng.choice([f"{s.replace('.', ',')}jt", f"{s.replace('.', ',')} juta", f"Rp{v:,}".replace(",", "."), f"{s} million" if lang == "en" else f"{s.replace('.', ',')}jt"])
    if v == 5000 and lang != "en" and rng.random() < 0.5:
        return "goceng"
    if v == 10000 and lang != "en" and rng.random() < 0.5:
        return "ceban"
    opts = [f"Rp{v:,}".replace(",", "."), f"{v:,}".replace(",", "."), f"Rp {v:,},-".replace(",", ".")]
    if v % 1000 == 0:
        opts += [f"{v // 1000}rb", f"{v // 1000}k", f"{v // 1000}rb", f"{v // 1000}k"] if lang != "en" else [f"{v // 1000}k", f"{v // 1000}k", f"Rp{v // 1000}k"]
    elif v % 500 == 0:
        opts += [f"{v / 1000:g}".replace(".", ",") + "rb"] if lang != "en" else [f"{v / 1000:g}k"]
    return rng.choice(opts)


def pick_price(rng, base):
    v = base * rng.choice([0.6, 0.75, 0.9, 1, 1, 1.1, 1.25, 1.5])
    step = 500 if v < 20000 else 1000 if v < 200000 else 5000 if v < 1_000_000 else rng.choice([100_000, 100_000, 50_000])
    return max(step, int(round(v / step) * step))


def make_item(rng, prod, lang, no_price=False):
    name_id, name_en, unit, base = prod
    name = name_en if lang == "en" else (name_en if lang == "mix" and rng.random() < 0.4 else name_id)
    if lang != "en" and rng.random() < 0.2:
        for pat, opts in VARIANTS:
            if re.search(pat, name):
                name += rng.choice(opts)
                break
    r = rng.random()
    if unit in ("kg", "liter") and r < 0.12:
        qty, qty_s, unit_label, unit_s = 0.5, ("half a" if lang == "en" else "setengah"), unit, None
        unit_s = rng.choice(UNIT_WORDS[unit][1 if lang == "en" else 0])
        if lang == "en":
            unit_s = {"kg": "kilo", "liter": "liter"}[unit]
    elif r < 0.07 and unit in ("pcs", None) and base < 300000:
        qty, qty_s, unit_label, unit_s = 12, ("a dozen" if lang == "en" else "selusin"), None, ""
    else:
        qty = rng.choice([1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 10, 12, 20, 24, 50]) if unit != "kg" else rng.choice([1, 2, 3, 5, 10, 25])
        nums = NUM_EN if lang == "en" else NUM_ID
        qty_s = nums[qty] if qty in nums and rng.random() < 0.15 else str(qty)
        u = rng.random()
        if unit and u < 0.75:
            unit_label = unit
            unit_s = rng.choice(UNIT_WORDS[unit][1 if lang == "en" else 0])
        elif u < 0.88 or unit is None:
            unit_label, unit_s = None, count_word(name_en if lang == "en" else name_id, lang) if rng.random() < 0.6 else ""
        else:
            unit_label, unit_s = "lusin", rng.choice(UNIT_WORDS["lusin"][1 if lang == "en" else 0])
            qty = rng.choice([1, 2, 3]); qty_s = str(qty)
        if qty == 1 and unit_s == "" and rng.random() < 0.3:
            qty_s = ""  # "ambil kopi robusta" -> qty 1
    price = pick_price(rng, base * (12 if unit_label == "lusin" else 1)) if rng.random() < 0.7 and not no_price else None
    if price is not None and base <= 40000 and unit_label != "lusin" and rng.random() < 0.15:
        price = rng.choice([5000, 10000])  # often written goceng / ceban
    size = rng.choice(SIZES) if unit in ("pcs", None) and lang != "en" and rng.random() < 0.12 else ""
    attr = ""
    if lang != "en" and not size and rng.random() < 0.25:
        for pat, forms, fill in ATTRS:
            if re.search(pat, name):
                attr = " " + rng.choice(forms).format(c=rng.choice(fill))
                break
    # surface
    qs = f"{qty_s} {unit_s}".strip() if qty_s or unit_s else ""
    if qs and isinstance(qty, int) and qty >= 2 and qty_s.isdigit() and rng.random() < 0.06:
        wrong = f"{qty + rng.choice([-1, 1])} {unit_s}".strip()
        qs = (f"{wrong}, sorry, {qs}" if lang == "en" else f"{wrong}, {rng.choice(['eh', 'ralat', 'eh salah'])} {qs} aja")
    if lang == "en":
        if qs:
            text = f"{qs} of {name}" if unit_s and rng.random() < 0.6 else f"{qs} {name}"
        else:
            text = f"the {name}"
    else:
        style = rng.random()
        mid = f" {rng.choice(KAK)}" if style >= 0.6 and rng.random() < 0.12 else ""
        text = (f"{name} {qs}" if style < 0.6 else f"{qs}{mid} {name}") if qs else name
        text = text.replace("  ", " ").strip()
        text += attr or (f" {size}" if size else "")
    if price is not None:
        m = money(rng, price, lang)
        per = (rng.choice(["@", "harga @", "", "satunya ", f"/{unit_s} " if unit_s else "@"] + (["sekilo "] if unit_label == "kg" else [])) if lang != "en"
               else rng.choice(["at ", "@ ", "", f"per {unit_s.rstrip('s')} " if unit_s else "each "]))
        if per.startswith("/"):
            text += f" {m}{per.strip()}"
        elif per.strip() in ("each", "satunya", "sekilo") or per.startswith("per "):
            text += f" {m} {per.strip()}" if lang == "en" and per.strip() == "each" else f" {per.strip()} {m}"
        else:
            text += f" {per}{m}".replace("@ ", "@") if per else f" {m}"
            if per == "" and qty != 1:
                text += " " + ("each" if lang == "en" else rng.choice(["satunya", "per item"]))
    if re.search(FOOD, name) and rng.random() < 0.25:
        text += ", " + rng.choice(NOTES_EN if lang == "en" else NOTES_ID)
    return text, {"name": (name + attr).lower(), "qty": qty, "unit": unit_label, "price": price}


def make_order(rng, lang, products):
    n_items = rng.choice([1, 1, 1, 1, 2, 2, 3])
    prods = rng.sample(products, n_items)
    only_total = rng.random() < 0.08
    parts, items = zip(*[make_item(rng, p, lang, no_price=only_total) for p in prods])
    items = list(items)
    joiner = rng.choice([", ", " sama ", " dan ", " + ", "; "]) if lang != "en" else rng.choice([", ", " and "])
    body = joiner.join(parts)
    if n_items >= 2 and rng.random() < 0.15:
        body = " ".join(f"{k + 1}. {p}" for k, p in enumerate(parts))
    total = None
    if rng.random() < 0.3 and all(i["price"] is not None for i in items):
        total = int(sum(i["price"] * i["qty"] for i in items))
        if total != sum(i["price"] * i["qty"] for i in items):
            total = None
    elif only_total:
        total = pick_price(rng, 150000)
    clauses = []
    if total is not None:
        clauses.append(f"total {money(rng, total, lang)}" if lang == "en" else rng.choice(["total {}", "total {}", "totalnya {}", "jadi {}", "{} semua", "{} semuanya"]).format(money(rng, total, lang)))
    payment = rng.choice(["cod", "transfer", "ewallet", None, None])
    if payment:
        word = rng.choice((PAY_EN if lang == "en" else PAY)[payment])
        if lang == "en" and word in ("GoPay", "OVO", "DANA", "ShopeePay", "e-wallet", "bank transfer"):
            word = rng.choice(["pay with ", "payment: ", "paying via ", ""]) + word
        clauses.append(word)
    elif rng.random() < 0.1:
        clauses.append(rng.choice(PAY_DISTRACT_EN if lang == "en" else PAY_DISTRACT))
    city = rng.choice(list(CITIES)) if rng.random() < 0.65 else None
    if city:
        alias = rng.choice(CITIES[city])
        clauses.append((rng.choice(["ship to ", "deliver to ", "send to "]) if lang == "en" else rng.choice(["kirim ke ", "krm ke ", "antar ke ", "alamat ", "ke ", ""])) + alias)
    if rng.random() < 0.25:
        clauses.append(rng.choice(TAILS_EN if lang == "en" else TAILS_ID))
    rng.shuffle(clauses)
    lead = (rng.choice(ORDER_EN) if lang == "en" else rng.choice(ORDER_ID))
    greet = "" if lang == "en" else rng.choice(GREET_ID)
    text = f"{greet}{lead} {body}"
    if clauses:
        text += rng.choice([", ", ". ", " "]) + ", ".join(clauses)
    if rng.random() < 0.15:
        ask = rng.choice(ASK_EN if lang == "en" or (lang == "mix" and rng.random() < 0.5) else ASK_ID).format(k=rng.choice(KAK))
        text += rng.choice([", ", ". ", " "]) + ask
    if rng.random() < 0.15:  # distractor city that is not the delivery city
        other = rng.choice([c for c in CITIES if c != city])
        alias = rng.choice(CITIES[other])
        pre = (rng.choice([f"We ship from {alias}. ", f"I'm in {alias}. ", f"My friend in {alias} recommended you. "]) if lang == "en"
               else rng.choice([f"toko kami di {alias} {rng.choice(KAK)}. ", f"sy dari {alias}, ", f"aku tinggal di {alias} tp "]))
        text = pre + text
    if lang != "en" and rng.random() < 0.4:
        for pat, rep in SLANG:
            if rng.random() < 0.5:
                text = re.sub(pat, rep, text)
    if lang == "mix":
        text = text.replace("kirim ke", rng.choice(["ship ke", "kirim to", "deliver ke"]), 1)
        text += rng.choice([" please", " ya kak", " thanks kak", ""])
    elif lang != "en" and rng.random() < 0.5:
        text += rng.choice([" ya", f" ya {rng.choice(KAK)}", " makasih", " ditunggu", "", " 🙏"])
    if rng.random() < 0.4:
        text = text.lower()
    label = {"items": items, "total": total, "payment": payment, "city": CITY_LABEL.get(city, city)}
    return re.sub(r"\s+", " ", text).strip(), label


def make_non_order(rng, lang, products):
    tmpl = rng.choice(NON_ORDERS_EN if lang == "en" else NON_ORDERS_ID)
    p = rng.choice(products)
    fit = [q for q in products if q[3] >= 1_000_000] if "{m} {p}" in tmpl or "{p} yg {m}" in tmpl else []
    p = rng.choice(fit) if fit and rng.random() < 0.6 else p
    text = tmpl.format(g=rng.choice(GREET_ID) if lang != "en" else "", k=rng.choice(KAK),
                       p=p[1] if lang == "en" else p[0], n=rng.randint(2, 10), m=money(rng, pick_price(rng, p[3]), lang), c=rng.choice(CITIES[rng.choice(list(CITIES))]),
                       pay=rng.choice(sum((PAY_EN if lang == "en" else PAY).values(), [])))
    return text, {"items": [], "total": None, "payment": None, "city": None}


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="+", default=[os.path.join(HERE, "dev.jsonl"), os.path.join(HERE, "holdout.jsonl"),
                                                       os.path.join(HERE, "final.jsonl")],
                    help="evaluation sets whose product names and near-duplicate messages are kept out of training")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    test = [json.loads(l) for path in a.exclude for l in open(path, encoding="utf-8") if l.strip()]
    test_names = {i["name"] for t in test for i in t["expected"]["items"]}
    products = [p for p in PRODUCTS if p[0] not in test_names and p[1] not in test_names]
    test_sh = [shingles(t["message"]) for t in test]
    seen, out, dropped = set(), [], 0
    while len(out) < a.n:
        lang = rng.choices(["id", "en", "mix"], [0.6, 0.25, 0.15])[0]
        text, label = (make_non_order if rng.random() < 0.3 else make_order)(rng, lang, products)
        sh = shingles(text)
        if text in seen or any(sh and len(sh & t) / len(sh | t) > 0.5 for t in test_sh):
            dropped += 1
            continue
        seen.add(text)
        out.append({"lang": lang, "message": text, "expected": label})
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(out), "dropped_duplicates": dropped, "products": len(products),
                      "products_removed_as_test_names": len(PRODUCTS) - len(products)}))


if __name__ == "__main__":
    main()
