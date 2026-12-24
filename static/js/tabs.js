/**
 * Step tabs: one tab per step, keyboard accessible (WAI-ARIA tabs pattern).
 *
 * The server marks the default tab (the first step that is not complete).
 * A URL hash naming a panel (e.g. #step-4-payoffs, which the app's redirects
 * already use) selects that panel instead. Links with [data-tab-link] switch
 * tabs without a page load.
 */
;(function () {
  const tablist = document.querySelector('.step-tabs[role="tablist"]')
  if (!tablist) return

  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'))
  const panelFor = (tab) => document.getElementById(tab.getAttribute('aria-controls'))
  const tabFor = (panelId) => tabs.find((t) => t.getAttribute('aria-controls') === panelId)

  // Jump straight to the top of the page. 'instant' overrides the page's
  // CSS scroll-behavior: smooth, so the new tab opens at the top at once.
  function toTop() {
    window.scrollTo({ top: 0, left: 0, behavior: 'instant' })
  }

  // Keep the active tab visible when the tab bar scrolls sideways on mobile,
  // without scrolling the page vertically (scrollIntoView would).
  function revealTab(tab) {
    const left = tab.offsetLeft - tablist.offsetLeft
    const right = left + tab.offsetWidth
    if (left < tablist.scrollLeft) tablist.scrollLeft = left
    else if (right > tablist.scrollLeft + tablist.clientWidth) tablist.scrollLeft = right - tablist.clientWidth
  }

  function activate(tab, { focus = false, updateHash = true, scroll = true } = {}) {
    if (!tab) return
    tabs.forEach((t) => {
      const selected = t === tab
      t.setAttribute('aria-selected', selected ? 'true' : 'false')
      t.tabIndex = selected ? 0 : -1
      panelFor(t).hidden = !selected
    })
    if (focus) tab.focus({ preventScroll: true })
    revealTab(tab)

    const id = tab.getAttribute('aria-controls')
    if (updateHash && location.hash !== '#' + id) {
      history.replaceState(null, '', '#' + id)
    }
    if (scroll) toTop()
    // Let components (e.g. table column navigation) re-measure
    document.dispatchEvent(new CustomEvent('tabshown', { detail: { panel: panelFor(tab) } }))
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => activate(tab))
    tab.addEventListener('keydown', (e) => {
      let next = null
      if (e.key === 'ArrowRight') next = tabs[(i + 1) % tabs.length]
      else if (e.key === 'ArrowLeft') next = tabs[(i - 1 + tabs.length) % tabs.length]
      else if (e.key === 'Home') next = tabs[0]
      else if (e.key === 'End') next = tabs[tabs.length - 1]
      if (next) {
        e.preventDefault()
        activate(next, { focus: true })
      }
    })
  })

  // "Go to Step N" / "Next: Step N" links
  document.addEventListener('click', (e) => {
    const link = e.target.closest('a[data-tab-link]')
    if (!link) return
    const tab = tabFor(link.getAttribute('href').slice(1))
    if (tab) {
      e.preventDefault()
      activate(tab, { focus: true })
    }
  })

  function fromHash() {
    const tab = location.hash ? tabFor(location.hash.slice(1)) : null
    return tab || tabFor(tablist.dataset.defaultTab) || tabs[0]
  }

  window.addEventListener('hashchange', () => {
    activate(fromHash(), { updateHash: false })
    // The browser scrolls to the #anchor after this event; undo that
    requestAnimationFrame(toTop)
  })

  // Initial tab: from the hash if it names a panel, else the server default.
  // Always open at the top: stop the browser jumping to the #step anchor or
  // restoring the old scroll position on reload.
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual'
  activate(fromHash(), { updateHash: false })
  window.addEventListener('load', toTop)
})()
