"""Write words.jsonl, the lesson word list. Edit LIST here, then run: python build_words.py

Each entry is "Indonesian=English". "/" separates accepted alternatives; the first one is taught.
"""
import json
import os

LIST = {
    "animals": "kucing=cat, anjing=dog, burung=bird, ikan=fish, ayam=chicken, bebek=duck, sapi=cow, kerbau=buffalo/water buffalo, kambing=goat, domba=sheep, kuda=horse, kelinci=rabbit/bunny, tikus=mouse/rat, gajah=elephant, singa=lion, harimau=tiger, monyet=monkey, beruang=bear, ular=snake, buaya=crocodile, katak/kodok=frog, kura-kura=turtle/tortoise, kupu-kupu=butterfly, lebah=bee, semut=ant, laba-laba=spider",
    "colours": "merah=red, biru=blue, kuning=yellow, hijau=green, oranye/jingga=orange, ungu=purple, merah muda/pink=pink, hitam=black, putih=white, cokelat/coklat=brown, abu-abu=grey/gray",
    "numbers": "satu=one/1, dua=two/2, tiga=three/3, empat=four/4, lima=five/5, enam=six/6, tujuh=seven/7, delapan=eight/8, sembilan=nine/9, sepuluh=ten/10",
    "body": "kepala=head, rambut=hair, mata=eye, telinga/kuping=ear, hidung=nose, mulut=mouth, gigi=tooth/teeth, lidah=tongue, leher=neck, bahu/pundak=shoulder, tangan=hand, jari=finger, perut=stomach/tummy/belly, punggung=back, lutut=knee, kaki=foot/leg/feet",
    "family": "ibu/mama=mother/mom/mum/mommy/mummy, ayah/bapak/papa=father/dad/daddy, kakak perempuan=older sister/big sister/sister, kakak laki-laki=older brother/big brother/brother, adik perempuan=younger sister/little sister/sister, adik laki-laki=younger brother/little brother/brother, nenek=grandmother/grandma/granny, kakek=grandfather/grandpa, bayi=baby, teman=friend, anak=child/kid",
    "food": "nasi=rice, roti=bread, telur=egg, daging=meat, sayur=vegetable, buah=fruit, pisang=banana, apel=apple, jeruk=orange, mangga=mango, semangka=watermelon, anggur=grape, nanas=pineapple, stroberi=strawberry, wortel=carrot, jagung=corn/maize, kentang=potato, tomat=tomato, keju=cheese, kue=cake, permen=candy/sweet, es krim=ice cream, cokelat/coklat=chocolate, garam=salt, gula=sugar",
    "drinks": "air=water, susu=milk, teh=tea, jus=juice, madu=honey",
    "home": "rumah=house/home, kamar=room, kamar tidur=bedroom, kamar mandi=bathroom, dapur=kitchen, pintu=door, jendela=window, meja=table, kursi=chair, tempat tidur/kasur=bed, bantal=pillow, selimut=blanket, lampu=lamp/light, jam dinding=clock, kunci=key, piring=plate, mangkuk/mangkok=bowl, gelas=glass, sendok=spoon, garpu=fork, sabun=soap, handuk=towel, sikat gigi=toothbrush, gayung=water dipper/dipper",
    "school": "sekolah=school, guru=teacher, buku=book, pensil=pencil, pulpen/bolpoin=pen, penghapus=eraser/rubber, penggaris=ruler, tas=bag, kertas=paper, gunting=scissors",
    "clothes": "baju=shirt/clothes, celana=pants/trousers, rok=skirt, topi=hat/cap, sepatu=shoe, kaus kaki/kaos kaki=sock, jaket=jacket, payung=umbrella, kacamata=glasses",
    "toys": "bola=ball, boneka=doll, mainan=toy, balon=balloon, layang-layang=kite, robot=robot",
    "vehicles": "mobil=car, sepeda=bicycle/bike, sepeda motor/motor=motorcycle/motorbike, bus/bis=bus, truk=truck/lorry, kereta/kereta api=train, pesawat/pesawat terbang=airplane/plane/aeroplane, perahu=boat, kapal=ship",
    "nature": "matahari=sun, bulan=moon, bintang=star, langit=sky, awan=cloud, hujan=rain, pelangi=rainbow, angin=wind, laut=sea, pantai=beach, gunung=mountain, sungai=river, pohon=tree, bunga=flower, daun=leaf, batu=stone/rock",
    "feelings": "senang/bahagia=happy, sedih=sad, marah=angry/mad, takut=scared/afraid, lapar=hungry, haus=thirsty, lelah/capek=tired, sakit=sick/ill",
    "opposites": "besar=big/large, kecil=small/little, panas=hot, dingin=cold, panjang=long, pendek=short, tinggi=tall/high, cepat=fast/quick, lambat=slow, baru=new, bersih=clean, kotor=dirty",
    "actions": "makan=eat, minum=drink, tidur=sleep, lari=run, berjalan/jalan kaki=walk, lompat=jump, duduk=sit, berdiri=stand, membaca/baca=read, menulis/tulis=write, menggambar=draw, menyanyi/nyanyi=sing, menari=dance, bermain/main=play, berenang/renang=swim",
}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    n = 0
    with open(os.path.join(here, "words.jsonl"), "w", encoding="utf-8") as f:
        for topic, entries in LIST.items():
            for entry in entries.split(", "):
                indo, en = (side.split("/") for side in entry.split("="))
                n += 1
                row = {"id": f"{topic}-{en[0].replace(' ', '-')}", "topic": topic, "id_words": indo, "en_words": en}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(n, "words")


if __name__ == "__main__":
    main()
