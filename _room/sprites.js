/* Draws the still poses in assets/img/phuc. Run "npm run sprites", open sprites.html, and call
   sprite("read") for the painted one or sprite("read", true) for the Wi-Fi view. */
import { Painter } from "./ink.js";
import { WIDTH, HEIGHT, strike, paintPose } from "./poses.js";

const painter = new Painter(document.querySelector("canvas"), true);
painter.resize(WIDTH, HEIGHT);
window.sprite = (name, wifi = false) => paintPose(painter, strike(name), wifi);
window.ready = true;
