(function () {
  'use strict';
  var root = document.documentElement;
  var themes = ['blueprint', 'signal', 'quantum'];
  var themeKey = 'phuc-portfolio-theme-v3';
  var motionKey = 'phuc-portfolio-motion-v2';
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  function read(key) { try { return localStorage.getItem(key); } catch (err) { return null; } }
  function write(key, value) { try { localStorage.setItem(key, value); } catch (err) {} }
  function theme(value) {
    if (themes.indexOf(value) < 0) value = 'blueprint';
    root.setAttribute('data-folio-theme', value);
    return value;
  }
  function motion(value) {
    var paused = value === 'off' || (value !== 'on' && reduced.matches);
    root.setAttribute('data-folio-motion', paused ? 'off' : 'on');
    return paused;
  }
  var preference = read(motionKey);
  theme(read(themeKey));
  motion(preference);
  function bind() {
    var select = document.getElementById('folio-theme');
    var button = document.getElementById('folio-motion');
    if (!select || !button) return;
    function updateMotion() {
      button.textContent = motion(preference) ? 'Play motion' : 'Pause motion';
    }
    select.value = theme(read(themeKey));
    select.addEventListener('change', function () { write(themeKey, theme(select.value)); });
    button.addEventListener('click', function () {
      preference = root.getAttribute('data-folio-motion') === 'off' ? 'on' : 'off';
      write(motionKey, preference);
      updateMotion();
    });
    if (reduced.addEventListener) reduced.addEventListener('change', updateMotion);
    window.addEventListener('storage', function (event) {
      if (event.key === themeKey) select.value = theme(read(themeKey));
      if (event.key === motionKey) { preference = read(motionKey); updateMotion(); }
    });
    updateMotion();
    select.parentElement.hidden = false;
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
}());
