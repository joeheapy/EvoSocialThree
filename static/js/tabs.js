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

  function activate(tab, { focus = false, updateHash = true, scroll = true } = {}) {
    if (!tab) return
    tabs.forEach((t) => {
      const selected = t === tab
      t.setAttribute('aria-selected', selected ? 'true' : 'false')
      t.tabIndex = selected ? 0 : -1
      panelFor(t).hidden = !selected
    })
    if (focus) tab.focus()
    // Keep the active tab visible when the tab bar scrolls sideways on mobile
    tab.scrollIntoView({ block: 'nearest', inline: 'nearest' })

    const id = tab.getAttribute('aria-controls')
    if (updateHash && location.hash !== '#' + id) {
      history.replaceState(null, '', '#' + id)
    }
    if (scroll) {
      const bar = document.querySelector('.step-tabs-bar')
      const top = bar ? bar.getBoundingClientRect().top + window.scrollY : 0
      if (window.scrollY > top) window.scrollTo({ top, behavior: 'auto' })
    }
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

  window.addEventListener('hashchange', () => activate(fromHash(), { updateHash: false }))

  // Initial tab: from the hash if it names a panel, else the server default.
  // Don't jump the page to the anchor; start at the top.
  activate(fromHash(), { updateHash: false, scroll: false })
  if (location.hash) window.scrollTo(0, 0)
})()
