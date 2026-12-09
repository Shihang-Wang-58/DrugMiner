import { expect, test } from '@playwright/test'


const BASE_URL = process.env.DRUGMINER_TEST_URL || 'http://127.0.0.1:3000'


test('adaptive Campaign templates submit their saved policy and remain contained on mobile', async ({ page }) => {
  const campaign = {
    id: 'adaptive-campaign-test',
    title: 'EGFR resistance landscape',
    objective: 'Prioritize testable hypotheses for inhibitors that retain activity against EGFR resistance variants while keeping measured assays and model predictions separate.',
    disease: 'Non-small cell lung cancer',
    targets: ['EGFR'],
    constraints: { candidate_smiles: ['COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1'] },
    campaign_type: 'hypothesis_discovery',
    review_policy: 'strict',
    hypothesis_limit: 5,
    status: 'draft',
    current_stage: 'draft',
    active_run: null,
    stages: [],
    hypotheses: [],
    reviews: [],
    decisions: [],
    runs: [],
  }
  let submitted = null

  await page.addInitScript(() => localStorage.setItem('drugminer_access_token', 'browser-test-token'))
  await page.route(/\/api\/auth\/me(?:\?.*)?$/, (route) => route.fulfill({
    status: 200,
    contentType: 'application/json',
    body: JSON.stringify({ id: 'browser-user', email: 'browser@example.test', name: 'Browser Test', role: 'user' }),
  }))
  await page.route(/\/api\/research\/campaigns(?:\/[^?]+)?(?:\?.*)?$/, async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (request.method() === 'POST' && path.endsWith('/research/campaigns')) {
      submitted = request.postDataJSON()
      await route.fulfill({ status: 201, contentType: 'application/json', body: JSON.stringify(campaign) })
      return
    }
    if (request.method() === 'GET' && path.endsWith(`/research/campaigns/${campaign.id}`)) {
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(campaign) })
      return
    }
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ campaigns: [] }) })
  })

  await page.goto(BASE_URL + '/research?new=1')
  await expect(page.getByRole('heading', { name: 'Research Campaigns' })).toBeVisible()
  await page.getByRole('button', { name: 'Evidence Review' }).click()
  await expect(page.getByLabel('Hypothesis count')).toHaveCount(0)
  await expect(page.getByLabel('Candidate SMILES (one per line)')).toHaveCount(0)
  await page.getByRole('button', { name: 'Candidate Triage' }).click()
  await expect(page.getByLabel('Candidate SMILES (one per line)')).toBeVisible()
  await page.getByRole('button', { name: 'Hypothesis Discovery' }).click()
  await page.getByRole('button', { name: 'Load EGFR example' }).click()
  await page.getByLabel('Review policy').selectOption('strict')
  await page.getByLabel('Hypothesis count').fill('5')
  await page.screenshot({ path: '/tmp/drugminer-adaptive-campaign-desktop.jpg', type: 'jpeg', quality: 75, fullPage: true })
  await page.getByRole('button', { name: 'Save campaign' }).click()
  await expect(page).toHaveURL(new RegExp(`/research/${campaign.id}$`))
  expect(submitted.campaign_type).toBe('hypothesis_discovery')
  expect(submitted.review_policy).toBe('strict')
  expect(submitted.hypothesis_limit).toBe(5)
  await expect(page.getByText(/Hypothesis Discovery · strict/)).toBeVisible()

  await page.setViewportSize({ width: 390, height: 844 })
  await page.reload()
  await expect(page.getByRole('heading', { name: campaign.title })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  await page.screenshot({ path: '/tmp/drugminer-adaptive-campaign-mobile.jpg', type: 'jpeg', quality: 75, fullPage: true })
})
