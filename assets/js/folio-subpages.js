(function () {
  'use strict';
  var root = document.documentElement;
  var motionKey = 'phuc-portfolio-motion-v3';
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  function read(key) { try { return localStorage.getItem(key); } catch (err) { return null; } }
  function write(key, value) { try { localStorage.setItem(key, value); } catch (err) {} }
  function motion(value) {
    var paused = value === 'off' || (value !== 'on' && reduced.matches);
    root.setAttribute('data-folio-motion', paused ? 'off' : 'on');
    return paused;
  }
  var preference = read(motionKey);
  motion(preference);
  function bind() {
    var button = document.getElementById('folio-motion');
    if (!button) return;
    function updateMotion() {
      button.textContent = motion(preference) ? 'Play motion' : 'Pause motion';
    }
    button.addEventListener('click', function () {
      preference = root.getAttribute('data-folio-motion') === 'off' ? 'on' : 'off';
      write(motionKey, preference);
      updateMotion();
    });
    if (reduced.addEventListener) reduced.addEventListener('change', updateMotion);
    window.addEventListener('storage', function (event) {
      if (event.key === motionKey) { preference = read(motionKey); updateMotion(); }
    });
    updateMotion();
    button.parentElement.hidden = false;
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
}());
