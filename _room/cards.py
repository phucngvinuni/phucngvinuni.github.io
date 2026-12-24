"""Draws the share pictures (1200 by 630) for every page.
Needs Playwright and the built site served on port 4000: python3 _room/cards.py"""

import asyncio, os, html
from playwright.async_api import async_playwright

O = "assets/img/cards"
os.makedirs(O, exist_ok=True)
C = [
    ("home", "Hi, I’m Phuc.", "Wireless sensing and semantic communications. Looking for a PhD from Fall 2027.", "phuc/room.webp", "room"),
    ("research", "Research", "What to measure, what to send, and how to do it on a small device. With models to try.", "phuc/think.webp", "pose"),
    ("publications", "Publications", "Wi-Fi sensing, semantic communications and smart aquaculture.", "", "wall"),
    ("projects", "Projects", "Systems I have built, alone or with a team. Some of them got wet.", "phuc/build.webp", "pose"),
    ("cv", "CV", "Research, publications, education and awards.", "phuc/cv.webp", "pose"),
    ("news", "News", "Papers, awards and moves since I started at VinUniversity.", "phuc/news.webp", "pose"),
    ("thanks", "With thanks", "To my mentors, colleagues, teachers, family and friends.", "phuc/bow.webp", "pose"),
    ("story", "The story so far", "From physics problems to Wi-Fi that sees people, in eight panels.", "story/sea.webp", "photo"),
    ("wave", "Wave at me", "This page can feel your hand move, without a camera.", "phuc/wave.webp", "pose"),
    ("sempose", "SemPose-Fi", "Wi-Fi poses in rooms the model has never seen. IEEE INFOCOM 2027.", "phuc/route.webp", "wide"),
    ("csi", "CSI viewer", "Open a Wi-Fi recording from an ESP32 in your browser.", "phuc/read.webp", "pose"),
    ("aquaculture", "Smart marine aquaculture", "From tanks in Hanoi to floating cages at sea.", "thumbs/nha-phu.webp", "photo"),
    (
        "wincart",
        "WinCart, a cart that finds the way",
        "Bluetooth positioning, voice and a language model, all on the cart.",
        "projects/wincart/screen.webp",
        "photo",
    ),
    ("scratch", "Neural networks from scratch", "Watch one learn to read digits in your browser.", "thumbs/cover-scratch.webp", "photo"),
    ("light", "Pictures sent by light", "Draw a digit and send it as 16 brightness levels of an LED.", "thumbs/vlc.webp", "photo"),
    ("drone", "A quadcopter with its own flight controller", "Written in C++, running 400 times a second.", "projects/drone/yaw-test.webp", "photo"),
    ("coupler", "A 1.8 GHz rat-race coupler", "Designed, simulated, made and measured twice.", "projects/rf-coupler/board.webp", "photo"),
    ("fall", "Thermal fall detection on a Jetson Orin", "One line of code caused most of its false alarms.", "thumbs/cover-fall.webp", "photo"),
    ("testbed", "Multi-room Wi-Fi testbed", "Measuring how pose models behave when the room changes.", "thumbs/cover-testbed.webp", "photo"),
    ("seeing", "Seeing with Wi-Fi", "A camera view rebuilt from the signal of two home routers.", "thumbs/wifi-full.webp", "photo"),
]
WALL = ["sempose", "tinysense", "cmambapose", "fisher", "chronosc", "aquasc"]
POS = {"story": "44%", "aquaculture": "26%", "fall": "84%", "wincart": "62%", "light": "40%"}
T = """<!doctype html><meta charset=utf-8><link rel=stylesheet href="/assets/css/site.css"><style>
body{{width:1200px;height:630px;overflow:hidden;position:relative;background:#faf7f0}}
.t{{position:absolute;left:64px;top:56px;width:{tw}px;height:518px;display:flex;flex-direction:column}}
.n{{font:600 27px/1 var(--serif);margin-bottom:auto}} h1{{font-size:{fs}px;line-height:1.04;margin-bottom:22px}} p{{font-size:29px;line-height:1.42;color:#4d4443}}
.u{{font:400 23px/1 var(--mono);color:#b8431f;margin-top:34px}}
.pose{{position:absolute;right:84px;bottom:-6px;height:560px}} .floor{{position:absolute;left:0;right:0;bottom:0;height:0}}
.room{{position:absolute;right:-26px;top:34px;width:690px}} .panel2{{position:absolute;right:0;top:0;width:560px;height:630px;clip-path:polygon(90px 0,100% 0,100% 100%,0 100%)}} .panel2 img{{width:100%;height:100%;object-fit:cover}}
.wide{{position:absolute;left:14px;bottom:4px;width:1176px}} .right{{left:704px;height:260px}} .right h1{{margin-bottom:12px}} .right .u{{display:none}}
.wall{{width:590px;display:grid;grid-template-columns:1fr 1fr;grid-template-rows:repeat(3,1fr);gap:9px;background:#231d20;clip-path:polygon(0 0,100% 0,100% 100%,0 100%)}}
.wall::before{{content:"";position:absolute;inset:0 auto 0 -9px;width:9px;background:#231d20}} .wall img{{min-height:0}}
svg{{position:absolute;inset:0}}</style>
<div class="t {side}"><div class=n>Nguyen Hong Phuc</div><h1>{t}</h1><p>{d}</p><div class=u>phucngvinuni.github.io</div></div>{art}"""


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1200, "height": 630})
        await pg.goto("http://localhost:4000/404.html")
        for k, t, d, img, kind in C:
            src = "/assets/img/" + img
            art = {
                "pose": f'<img class=pose src="{src}">',
                "room": f'<img class=room src="{src}">',
                "wide": f'<img class=wide src="{src}">',
                "photo": f'<div class=panel2><img src="{src}" style="object-position:{POS.get(k,"50%")} 50%"></div><svg viewBox="0 0 1200 630"><path d="M730 0 640 630" fill="none" stroke="#231d20" stroke-width="9"/></svg>',
                "wall": '<div class="panel2 wall">' + "".join(f'<img src="/assets/img/papers/{n}.webp">' for n in WALL) + "</div>",
            }[kind]
            tw = {"pose": 700, "room": 500, "photo": 520, "wall": 500, "wide": 440}[kind]
            fs = 80 if kind == "wall" else 92 if len(t) < 16 else 66 if len(t) < 34 else 58
            await pg.set_content(
                T.format(
                    t=html.escape(t).replace("rat-race", "<span class=nb>rat-race</span>").replace("Wi-Fi", "<span class=nb>Wi-Fi</span>"),
                    d=html.escape(d).replace("IEEE INFOCOM 2027", "<span class=nb>IEEE INFOCOM 2027</span>"),
                    art=art,
                    tw=tw,
                    side="right" if kind == "wide" else "",
                    fs=fs,
                )
                .replace('href="/', 'href="http://localhost:4000/')
                .replace('src="/', 'src="http://localhost:4000/'),
                wait_until="networkidle",
            )
            await pg.evaluate("document.fonts.ready")
            await pg.screenshot(path=f"{O}/{k}.jpg", type="jpeg", quality=84)
        await b.close()


asyncio.run(main())
