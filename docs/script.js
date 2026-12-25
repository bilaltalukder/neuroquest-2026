(() => {
  const toggle = document.querySelector('.menu-toggle');
  const nav = document.querySelector('.primary-nav');
  if (toggle && nav) {
    toggle.addEventListener('click', () => {
      const open = toggle.getAttribute('aria-expanded') !== 'true';
      toggle.setAttribute('aria-expanded', String(open));
      nav.classList.toggle('is-open', open);
    });
    nav.querySelectorAll('a').forEach((link) => link.addEventListener('click', () => {
      toggle.setAttribute('aria-expanded', 'false');
      nav.classList.remove('is-open');
    }));
  }

  const buttons = document.querySelectorAll('.switch-button');
  const grouped = document.querySelector('#grouped-results');
  const segment = document.querySelector('#segment-results');
  const kicker = document.querySelector('#result-kicker');
  const title = document.querySelector('#result-title');
  const copy = document.querySelector('#result-copy');
  const caveat = document.querySelector('#result-caveat');
  const explanations = {
    grouped: {
      kicker: 'UNSEEN PARTICIPANTS',
      title: 'Grouped validation',
      copy: 'All windows from each test participant are kept out of training. Each participant is evaluated as someone the model has not seen.',
      caveat: 'This is the primary participant-independent estimate in this dataset, not external validation.'
    },
    segment: {
      kicker: 'PARTICIPANTS IN BOTH SETS',
      title: 'Random segment split',
      copy: 'Windows are split within each participant. The held-out windows come from people whose other windows were included in training.',
      caveat: 'These are participant-level aggregated scores from a participant-overlapping split; they are not estimates for unseen participants.'
    }
  };
  buttons.forEach((button) => button.addEventListener('click', () => {
    const selected = button.dataset.view;
    const isGrouped = selected === 'grouped';
    buttons.forEach((item) => {
      const active = item === button;
      item.classList.toggle('is-active', active);
      item.setAttribute('aria-pressed', String(active));
    });
    grouped.classList.toggle('is-hidden', !isGrouped);
    grouped.setAttribute('aria-hidden', String(!isGrouped));
    segment.classList.toggle('is-hidden', isGrouped);
    segment.setAttribute('aria-hidden', String(isGrouped));
    const content = explanations[selected];
    kicker.textContent = content.kicker;
    title.textContent = content.title;
    copy.textContent = content.copy;
    caveat.textContent = content.caveat;
  }));
})();
