"""Original procedural language and dialogue exercises, dedicated to CC0-1.0.

All the text and examples are authored here. No chat logs, network access,
external corpora or randomness enter the generator. Each domain interleaves
16 families with 16 × 16 combinations. The eight review texts use separate
vocabulary and scenarios and never enter a subsequent training cycle.
"""

DOMAINS = ("languages", "dialogue")

# Parallel phrases in European Portuguese, English, Spanish, French, German
# and Japanese. Keep articles and inflected prepositions with their nouns.
_THINGS = (
    ("o livro", "the book", "el libro", "le livre", "das Buch", "本"),
    ("a chave", "the key", "la llave", "la clé", "der Schlüssel", "鍵"),
    ("a mochila", "the backpack", "la mochila", "le sac à dos", "der Rucksack", "リュック"),
    ("o relógio", "the watch", "el reloj", "la montre", "die Uhr", "腕時計"),
    ("a fotografia", "the photo", "la foto", "la photo", "das Foto", "写真"),
    ("o mapa", "the map", "el mapa", "la carte", "die Karte", "地図"),
    ("a carta", "the letter", "la carta", "la lettre", "der Brief", "手紙"),
    ("a camisola", "the sweater", "el jersey", "le pull", "der Pullover", "セーター"),
    ("o telemóvel", "the mobile phone", "el móvil", "le portable", "das Handy", "携帯電話"),
    ("a caneta", "the pen", "el bolígrafo", "le stylo", "der Stift", "ペン"),
    ("o caderno", "the notebook", "el cuaderno", "le cahier", "das Heft", "ノート"),
    ("a chávena", "the cup", "la taza", "la tasse", "die Tasse", "カップ"),
    ("o chapéu", "the hat", "el sombrero", "le chapeau", "der Hut", "帽子"),
    ("o casaco", "the coat", "el abrigo", "le manteau", "der Mantel", "コート"),
    ("a revista", "the magazine", "la revista", "le magazine", "die Zeitschrift", "雑誌"),
    ("a toalha", "the towel", "la toalla", "la serviette", "das Handtuch", "タオル"),
)
_PLACES = (
    ("em cima da mesa", "on the table", "sobre la mesa", "sur la table", "auf dem Tisch", "テーブルの上"),
    ("no jardim", "in the garden", "en el jardín", "dans le jardin", "im Garten", "庭"),
    ("na cozinha", "in the kitchen", "en la cocina", "dans la cuisine", "in der Küche", "台所"),
    ("no carro", "in the car", "en el coche", "dans la voiture", "im Auto", "車の中"),
    ("na mala", "in the suitcase", "en la maleta", "dans la valise", "im Koffer", "スーツケースの中"),
    ("no escritório", "in the office", "en la oficina", "au bureau", "im Büro", "事務所"),
    ("na cadeira", "on the chair", "en la silla", "sur la chaise", "auf dem Stuhl", "椅子の上"),
    ("junto à janela", "by the window", "junto a la ventana", "près de la fenêtre", "am Fenster", "窓のそば"),
    ("na biblioteca", "in the library", "en la biblioteca", "à la bibliothèque", "in der Bibliothek", "図書館"),
    ("na entrada", "at the entrance", "en la entrada", "à l’entrée", "am Eingang", "入り口"),
    ("debaixo da cama", "under the bed", "debajo de la cama", "sous le lit", "unter dem Bett", "ベッドの下"),
    ("na sala", "in the living room", "en el salón", "dans le salon", "im Wohnzimmer", "居間"),
    ("no armário", "in the cupboard", "en el armario", "dans le placard", "im Schrank", "戸棚の中"),
    ("no sofá", "on the sofa", "en el sofá", "sur le canapé", "auf dem Sofa", "ソファの上"),
    ("na escola", "at school", "en la escuela", "à l’école", "in der Schule", "学校"),
    ("na varanda", "on the balcony", "en el balcón", "sur le balcon", "auf dem Balkon", "バルコニー"),
)

# Infinitives, including the German verb at the end of the phrase. Japanese
# uses the polite nonpast form as a complete reply about a future plan.
_PLANS = (
    ("ler o jornal", "read the newspaper", "leer el periódico", "lire le journal", "Zeitung lesen", "新聞を読みます"),
    ("fazer pão", "bake bread", "hacer pan", "faire du pain", "Brot backen", "パンを焼きます"),
    ("nadar", "go swimming", "nadar", "nager", "schwimmen gehen", "泳ぎに行きます"),
    ("apanhar o comboio", "take the train", "tomar el tren", "prendre le train", "den Zug nehmen", "電車に乗ります"),
    ("regar as plantas", "water the plants", "regar las plantas", "arroser les plantes", "die Pflanzen gießen", "植物に水をやります"),
    ("tocar piano", "play the piano", "tocar el piano", "jouer du piano", "Klavier spielen", "ピアノを弾きます"),
    ("escrever um poema", "write a poem", "escribir un poema", "écrire un poème", "ein Gedicht schreiben", "詩を書きます"),
    ("ouvir música", "listen to music", "escuchar música", "écouter de la musique", "Musik hören", "音楽を聴きます"),
    ("fazer compras", "go shopping", "ir de compras", "faire les courses", "einkaufen gehen", "買い物に行きます"),
    ("estudar inglês", "study English", "estudiar inglés", "étudier l’anglais", "Englisch lernen", "英語を勉強します"),
    ("fazer sopa", "make soup", "preparar sopa", "préparer de la soupe", "Suppe kochen", "スープを作ります"),
    ("lavar o carro", "wash the car", "lavar el coche", "laver la voiture", "das Auto waschen", "車を洗います"),
    ("ver um filme", "watch a film", "ver una película", "regarder un film", "einen Film sehen", "映画を見ます"),
    ("comprar fruta", "buy fruit", "comprar fruta", "acheter des fruits", "Obst kaufen", "果物を買います"),
    ("andar de bicicleta", "ride my bike", "montar en bicicleta", "faire du vélo", "Rad fahren", "自転車に乗ります"),
    ("tirar fotografias", "take photos", "sacar fotos", "prendre des photos", "Fotos machen", "写真を撮ります"),
)
_WHEN = (
    ("amanhã", "tomorrow", "mañana", "demain", "morgen", "明日"),
    ("hoje", "today", "hoy", "aujourd’hui", "heute", "今日"),
    ("depois de amanhã", "the day after tomorrow", "pasado mañana", "après-demain", "übermorgen", "明後日"),
    ("na segunda-feira", "on Monday", "el lunes", "lundi", "am Montag", "月曜日"),
    ("na terça-feira", "on Tuesday", "el martes", "mardi", "am Dienstag", "火曜日"),
    ("na quarta-feira", "on Wednesday", "el miércoles", "mercredi", "am Mittwoch", "水曜日"),
    ("na quinta-feira", "on Thursday", "el jueves", "jeudi", "am Donnerstag", "木曜日"),
    ("na sexta-feira", "on Friday", "el viernes", "vendredi", "am Freitag", "金曜日"),
    ("no sábado", "on Saturday", "el sábado", "samedi", "am Samstag", "土曜日"),
    ("no domingo", "on Sunday", "el domingo", "dimanche", "am Sonntag", "日曜日"),
    ("esta semana", "this week", "esta semana", "cette semaine", "diese Woche", "今週"),
    ("na próxima semana", "next week", "la semana que viene", "la semaine prochaine", "nächste Woche", "来週"),
    ("este mês", "this month", "este mes", "ce mois-ci", "diesen Monat", "今月"),
    ("no próximo mês", "next month", "el mes que viene", "le mois prochain", "nächsten Monat", "来月"),
    ("este ano", "this year", "este año", "cette année", "dieses Jahr", "今年"),
    ("no próximo ano", "next year", "el año que viene", "l’année prochaine", "nächstes Jahr", "来年"),
)


def _languages(kind, i, j):
    pt, en, es, fr, de, ja = _THINGS[i]
    onde, where, donde, lieu, ort, place = _PLACES[j]
    plano, plan, tarea, projet, ziel, action = _PLANS[i]
    quando, when, cuando, quand, wann, day = _WHEN[j]
    if kind == 0:
        return f"Como se diz em inglês «{pt.capitalize()} está {onde}»?\n{en.capitalize()} is {where}."
    if kind == 1:
        return f"O que vais fazer {quando}?\nEstou a pensar em {plano}."
    if kind == 2:
        return f"Perdona, ¿has visto {es}?\nSí, está {donde}."
    if kind == 3:
        return f"How do you say “I’ll {plan} {when}” in French?\nJe vais {projet} {quand}."
    if kind == 4:
        subject = de[0].upper() + de[1:]
        return f"Bilde eine Frage. {subject} ist {ort}.\nIst {de} {ort}?"
    if kind == 5:
        return f"{day}は何をする予定ですか。\n{action}。"
    if kind == 6:
        return f"Traduce al portugués «{es.capitalize()} está {donde}».\n{pt.capitalize()} está {onde}."
    if kind == 7:
        return f"Make this negative. I’ll {plan} {when}.\nI won’t {plan} {when}."
    if kind == 8:
        return f"Dis-moi, où est {fr} ?\n{lieu.capitalize()}, si je me souviens bien."
    if kind == 9:
        return f"Em alemão, como digo «Vou {plano} {quando}»?\nIch werde {wann} {ziel}."
    if kind == 10:
        return f"What does «{ja}は{place}にあります» mean?\n{en.capitalize()} is {where}."
    if kind == 11:
        return f"Pasa la frase al plural. Voy a {tarea} {cuando}.\nVamos a {tarea} {cuando}."
    if kind == 12:
        return f"Where did you last see {en}?\nI saw it {where}."
    if kind == 13:
        return f"Passa para a terceira pessoa. Vou {plano} {quando}.\nEla vai {plano} {quando}."
    if kind == 14:
        if j % 2:
            br = {"o telemóvel": "o celular", "a chávena": "a xícara", "a camisola": "o suéter"}.get(pt, pt)
            return f"Você sabe onde está {br}?\nSei, sim. Está {onde}."
        return f"Desculpa, sabes onde está {pt}?\nSei, está {onde}."
    return f"Translate into Portuguese. I’ll {plan} {when}.\nVou {plano} {quando}."


_FIRST = ("Ana", "Lena", "Joana", "Mia", "Camila", "Eva", "Sara", "Nadia",
          "Vera", "Yara", "Inês", "Marta", "Rita", "Mei", "Fátima", "Tina")
_SECOND = ("Leo", "Ivo", "Ravi", "Amir", "David", "Jorge", "Nuno", "Ben",
           "Tom", "Ken", "Hugo", "José", "Diego", "Ali", "Bruno", "Luis")
_EVENTS = ("picnic", "concert", "rehearsal", "interview", "workshop", "match", "lesson", "tour",
           "meeting", "class", "recital", "race", "exhibition", "party", "play", "lecture")
_GOODS = ("apples", "oranges", "pears", "peaches", "lemons", "plums", "cherries", "limes",
          "rolls", "muffins", "biscuits", "cakes", "buns", "sandwiches", "pies", "cookies")
_ADVICE = (
    ("it's raining", "Take an umbrella to stay dry."),
    ("the room is too dark to read", "Turn on a lamp so you can see the page."),
    ("my tea is too hot", "Wait a bit so the tea can cool."),
    ("my bag is too heavy", "Leave some things behind to lighten the load."),
    ("my pencil is blunt", "Use a sharpener to give it a point."),
    ("the soup is getting cold", "Cover the pot to slow the loss of heat."),
    ("my phone battery is low", "Plug it into a charger to restore the charge."),
    ("I keep forgetting my tasks", "Make a checklist so you can see what is left."),
    ("the queue is long", "Allow extra time so you can wait your turn."),
    ("I keep losing my keys", "Put them in the same bowl so you know where to look."),
    ("the music is too loud", "Turn the volume down to make it quieter."),
    ("I have too many papers on my desk", "Sort them into folders to clear some space."),
    ("I'm out of envelopes", "Fold a sheet of paper into a pocket for your letter."),
    ("the sun is in my eyes", "Wear a hat with a brim to shade your eyes."),
    ("my hands are cold", "Put on gloves to keep the warmth in."),
    ("I need to wake up early", "Set an alarm so it rings at the right time."),
)


def _dialogue(kind, i, j):
    a, b = _FIRST[i], _SECOND[j]
    item, place = _THINGS[i][1], _PLACES[j][1]
    event = _EVENTS[i]
    if kind == 0:
        question, answer = ("first", a) if (i + j // 2) % 2 else ("last", b)
        return (f"{a} arrived before Luz. {b} arrived after Luz.\nWho arrived {question}?\n"
                f"{answer}. The order was {a}, Luz, then {b}.")
    if kind == 1:
        return (f"Our {event} is on 20 May.\nDid you say 20 May?\nSorry, I meant {j+1} May.\n"
                f"Got it. The new date for the {event} is {j+1} May.")
    if kind == 2:
        return (f"{a} handed {item} to her brother {b}. He put it away.\nWhat did he put away?\n"
                f"{b} put away {item}. That’s what “it” refers to.")
    if kind == 3:
        available, needed = 5 * (i + 1), 5 * (j + 1)
        if available < needed:
            answer = f"No, you need {needed - available} more minutes."
        elif available == needed:
            answer = "Yes, you have exactly enough time."
        else:
            answer = f"Yes, with {available - needed} minutes to spare."
        return (f"I have {available} minutes. The walk takes {needed} minutes.\n"
                f"Can I get there in time?\n{answer}")
    if kind == 4:
        x, y = i + 2, j + 2
        food = _GOODS[(i + j) % 16]
        return (f"I packed {x} {food}.\nThen what happened?\nI added {y} more. How many now?\n"
                f"{x + y} {food}, because {x} plus {y} is {x + y}.")
    if kind == 5:
        finish, duration = 7 + i, 5 * (j + 1)
        hour, minute = divmod(60 * finish - duration, 60)
        return (f"I need to arrive by {finish:02}:00.\nHow long is the trip?\n{duration} minutes. When should I leave?\n"
                f"By {hour:02}:{minute:02}. Count back {duration} minutes from arrival.")
    if kind == 6:
        return (f"I need a ticket for the {event}.\nWho is it for?\nFor {b}.\n"
                f"So you need one ticket for {b} to attend the {event}.")
    if kind == 7:
        start, duration = 6 + i, 5 * (j + 1)
        hour, minute = divmod(60 * start + duration, 60)
        return (f"O autocarro partiu às {start}h. A viagem durou {duration} minutos.\n"
                f"Quando chegou?\nÀs {hour}h{minute:02}. Somei {duration} minutos à hora de partida.")
    if kind == 8:
        problem, advice = _ADVICE[j]
        return f"Can you help me, {a}?\nWhat’s wrong?\nWell, {problem}.\n{advice}"
    if kind == 9:
        missing, holder = (a, b) if (i + j // 2) % 2 else (b, a)
        return (f"Either {a} or {b} has the only key.\n{missing} doesn’t have it. Who does?\n"
                f"{holder} must have it. We ruled out {missing}.")
    if kind == 10:
        old, days = j + 1, i + 2
        month, day = divmod(old + days - 1, 30)
        return (f"The {event} is on {old} June.\nMove it {days} days later. What date is that?\n"
                f"{day + 1} {('June', 'July')[month]}. Count forward {days} days from {old} June.")
    if kind == 11:
        width, thick = 40 + i, 2 + j
        count, leftover = divmod(width, thick)
        return (f"My shelf has {width} cm free. Each book is {thick} cm thick. How many fit side by side?\n"
                f"{count} books. They take up {count*thick} cm, leaving {leftover} cm.")
    if kind == 12:
        return (f"{a} invited {b} to the {_EVENTS[(i + j) % 16]}.\nDid {b} come?\n"
                f"We don’t know. An invitation alone doesn’t tell us whether {b} came.")
    if kind == 13:
        return (f"A {a} emprestou um lápis ao {b}.\nQuem ficou com o lápis?\n"
                f"O {b}, porque foi ele que o recebeu.\nE de quem é?\nContinua a ser da {a}.")
    if kind == 14:
        return (f"I put {item} in a box and left the box {place}.\nWhere should I look for {item}?\n"
                f"Inside the box {place}. That’s where you left it.")
    facts = f"Everyone in the choir can read music. {a} is in the choir. {b} can read music."
    if (i + j // 2) % 2:
        return f"{facts}\nCan {a} read music?\nYes. The rule covers every choir member."
    return f"{facts}\nMust {b} be in the choir?\nNo. Other people can read music too."


# Reserved exercises are independently written, with unfamiliar examples
# instead of alternate phrasings of training questions.
_REVIEW = {
    "languages": (
        "Como se diz «Perdi o último elétrico» em inglês?\nI missed the last tram.",
        "Podes emprestar-me a tua régua?\nClaro, mas devolve-ma antes do intervalo.",
        "What is the past tense of “I catch a fish”?\nI caught a fish.",
        "En español, ¿cuál es el plural de «luz»?\nEl plural es «luces».",
        "Où allons-nous cet été ?\nNous allons en Bretagne pour voir la mer.",
        "Wie lautet die Mehrzahl von „Haus“?\nDie Mehrzahl ist „Häuser“.",
        "駅までどうやって行きますか。\nバスで行きます。",
        "Você quer um suco de abacaxi?\nQuero, sim. Sem açúcar, por favor.",
    ),
    "dialogue": (
        "Alba is taller than Pia. Pia is taller than Nora.\nWho is shortest?\nNora. Both others are taller.",
        "Bring the red scarf.\nRed?\nSorry, the violet one.\nViolet it is. That was your correction.",
        "Otto opened a parcel. It contained a bell.\nWhat contained the bell?\nThe parcel. That’s what “it” means.",
        "I need directions.\nWhere are you heading?\nTo the pier.\nWhich pier? The town has two.",
        "I need 38 seats. Will a coach with 36 do?\nNo. You would be two seats short.",
        "The ink is still wet. Can I close the diary?\nWait until it dries so it won’t smudge.",
        "There were 28 ducks. Six swam away. How many stayed?\nTwenty-two. Subtract six from 28.",
        "Tenho de chegar às 9h30. Demoro 23 minutos a pé.\nQuando devo sair?\nAté às 9h07, para teres os 23 minutos.",
    ),
}


def lesson(domain: str, index: int) -> str:
    """Return one lesson by position. Positions 4096 to 4103 are review only."""
    if domain not in DOMAINS or type(index) is not int or index < 0:
        raise ValueError("invalid language lesson")
    if 4096 <= index < 4104:
        return _REVIEW[domain][index - 4096]
    if index >= 4104:
        index -= 8
    # Each block of 16 covers all families. Rotate their two phrase choices
    # at different speeds to avoid a whole block about one time or object.
    block, kind = divmod(index % 4096, 16)
    i = (block + 5 * kind) % 16
    j = (block // 16 + 7 * i + 3 * kind) % 16
    return (_languages if domain == "languages" else _dialogue)(kind, i, j)
