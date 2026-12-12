/* 슬라이드 이동, 화면 맞춤, 한눈에 보기. 의존성 없음.
   →/Space/PageDown 다음 · ←/PageUp 이전 · Home/End · G 한눈에 보기 · T 이름표 · F 전체 화면 */
(function () {
  var W = 1280, H = 720;
  var deck = document.querySelector('.deck');
  var slides = Array.prototype.slice.call(deck.querySelectorAll('.slide'));
  var body = document.body;
  var cur = 0;

  slides.forEach(function (s, i) {
    var num = s.querySelector('.s-num');
    if (num) num.textContent = (i + 1) + ' / ' + slides.length;
    if (s.dataset.t) {
      var tag = document.createElement('span');
      tag.className = 't-tag';
      tag.textContent = s.dataset.t + ' · ' + s.dataset.name + (s.dataset.for ? ' · 시놉시스 ' + s.dataset.for : '');
      s.appendChild(tag);
    }
    s.addEventListener('click', function () {
      if (body.classList.contains('overview')) { show(i); overview(false); }
    });
  });

  // 템플릿 인덱스: data-t가 붙은 슬라이드 목록
  var index = document.getElementById('t-index');
  if (index) {
    slides.forEach(function (s, i) {
      if (!s.dataset.t) return;
      var a = document.createElement('a');
      a.href = '#' + (i + 1);
      [['step', s.dataset.t], ['', s.dataset.name], ['', s.dataset.for ? '시놉시스 ' + s.dataset.for : '추가']].forEach(function (c) {
        var span = document.createElement('span');
        if (c[0]) span.className = c[0];
        span.textContent = c[1];
        a.appendChild(span);
      });
      index.appendChild(a);
    });
  }

  function show(i) {
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach(function (s, j) { s.classList.toggle('is-active', j === cur); });
    if (location.hash !== '#' + (cur + 1)) history.replaceState(null, '', '#' + (cur + 1));
  }

  function fit() {
    if (body.classList.contains('overview')) { deck.style.transform = ''; return; }
    var k = Math.min(window.innerWidth / W, window.innerHeight / H);
    deck.style.transform = 'translate(-50%, -50%) scale(' + k + ')';
  }

  function overview(on) {
    body.classList.toggle('overview', on);
    fit();
    if (on) slides[cur].scrollIntoView({ block: 'center' });
  }

  function fromHash() {
    var n = parseInt(location.hash.slice(1), 10);
    show(isNaN(n) ? 0 : n - 1);
  }

  document.addEventListener('keydown', function (e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    var k = e.key;
    if (k === 'ArrowRight' || k === 'PageDown' || k === ' ' || k === 'ArrowDown') show(cur + 1);
    else if (k === 'ArrowLeft' || k === 'PageUp' || k === 'ArrowUp') show(cur - 1);
    else if (k === 'Home') show(0);
    else if (k === 'End') show(slides.length - 1);
    else if (k === 'g' || k === 'G') overview(!body.classList.contains('overview'));
    else if (k === 'Escape') overview(false);
    else if (k === 't' || k === 'T') body.classList.toggle('clean');
    else if (k === 'f' || k === 'F') {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen();
    } else return;
    e.preventDefault();
  });
  window.addEventListener('resize', fit);
  window.addEventListener('hashchange', fromHash);

  fromHash();
  fit();
})();
