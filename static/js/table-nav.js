/**
 * Column navigation for wide tables.
 *
 * Every .table-scroll scrolls sideways when its table is wider than the
 * screen. When it does, a small bar appears above it with previous/next
 * buttons that step one column at a time and a "Columns 2–4 of 9" counter.
 * The first column (.sticky-col) stays pinned, so the buttons line each
 * column up just to the right of it. Swiping and trackpad scrolling still work.
 */
;(function () {
  function setup(scroller) {
    if (scroller.dataset.navReady) return
    scroller.dataset.navReady = '1'
    const table = scroller.querySelector('table')
    if (!table || !table.tHead) return

    const nav = document.createElement('div')
    nav.className = 'table-nav'
    nav.hidden = true
    nav.innerHTML =
      '<span class="table-nav-status" aria-live="polite"></span>' +
      '<span class="table-nav-buttons">' +
      '<button type="button" class="table-nav-btn" data-dir="-1" aria-label="Previous column">‹</button>' +
      '<button type="button" class="table-nav-btn" data-dir="1" aria-label="Next column">›</button>' +
      '</span>'
    scroller.parentNode.insertBefore(nav, scroller)
    const status = nav.querySelector('.table-nav-status')
    const prev = nav.querySelector('[data-dir="-1"]')
    const next = nav.querySelector('[data-dir="1"]')

    // Header cells of the last header row describe the columns
    const headRow = table.tHead.rows[table.tHead.rows.length - 1]
    const cols = () => Array.from(headRow.cells)
    const stickyWidth = () => {
      const first = headRow.cells[0]
      return first && first.classList.contains('sticky-col') ? first.offsetWidth : 0
    }

    function visibleRange() {
      const left = scroller.scrollLeft + stickyWidth()
      const right = scroller.scrollLeft + scroller.clientWidth
      const cells = cols()
      let first = -1
      let last = -1
      cells.forEach((c, i) => {
        if (c.classList.contains('sticky-col')) return
        const l = c.offsetLeft
        const r = l + c.offsetWidth
        if (l >= left - 2 && r <= right + 2) {
          if (first < 0) first = i
          last = i
        }
      })
      // A column wider than the view: count the one at the left edge
      if (first < 0) {
        const i = cells.findIndex((c) => !c.classList.contains('sticky-col') && c.offsetLeft + c.offsetWidth > left + 2)
        first = last = Math.max(i, 0)
      }
      return { first, last, total: cells.length }
    }

    function update() {
      const overflow = scroller.scrollWidth > scroller.clientWidth + 1
      nav.hidden = !overflow
      scroller.classList.toggle('is-scrollable', overflow)
      if (!overflow) return
      const max = scroller.scrollWidth - scroller.clientWidth
      scroller.classList.toggle('can-scroll-left', scroller.scrollLeft > 1)
      scroller.classList.toggle('can-scroll-right', scroller.scrollLeft < max - 1)
      prev.disabled = scroller.scrollLeft <= 1
      next.disabled = scroller.scrollLeft >= max - 1
      const { first, last, total } = visibleRange()
      const pinned = stickyWidth() ? 'Column 1 pinned · ' : ''
      status.textContent =
        first === last
          ? `${pinned}Column ${first + 1} of ${total}`
          : `${pinned}Columns ${first + 1}–${last + 1} of ${total}`
    }

    function step(dir) {
      const left = scroller.scrollLeft + stickyWidth()
      const cells = cols().filter((c) => !c.classList.contains('sticky-col'))
      let target
      if (dir > 0) {
        target = cells.find((c) => c.offsetLeft > left + 2)
      } else {
        target = cells.filter((c) => c.offsetLeft < left - 2).pop()
      }
      if (!target) {
        // Last column is wider than the view: show the rest of it
        const max = scroller.scrollWidth - scroller.clientWidth
        scroller.scrollTo({ left: dir > 0 ? max : 0, behavior: 'smooth' })
        return
      }
      scroller.scrollTo({ left: target.offsetLeft - stickyWidth(), behavior: 'smooth' })
    }

    prev.addEventListener('click', () => step(-1))
    next.addEventListener('click', () => step(1))
    scroller.addEventListener('scroll', update, { passive: true })
    if ('ResizeObserver' in window) new ResizeObserver(update).observe(scroller)
    window.addEventListener('resize', update)
    document.addEventListener('tabshown', update)
    update()
  }

  function init() {
    document.querySelectorAll('.table-scroll').forEach((s) => {
      if (!s.closest('.skeleton')) setup(s)
    })
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init)
  else init()
})()
