import { expect, test } from '@playwright/test'

const BASE_URL = process.env.DRUGMINER_TEST_URL || 'http://127.0.0.1:5175'
const EMAIL = process.env.DRUGMINER_TEST_EMAIL || ''
const PASSWORD = process.env.DRUGMINER_TEST_PASSWORD || ''

test.describe.configure({ mode: 'serial' })
test.skip(!EMAIL || !PASSWORD, 'Set DRUGMINER_TEST_EMAIL and DRUGMINER_TEST_PASSWORD to a verified test account')
let sharedToken = ''
test.setTimeout(120_000)

test.use({
  launchOptions: {
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  },
})

async function signIn(page) {
  if (sharedToken) {
    await page.addInitScript((token) => localStorage.setItem('drugminer_access_token', token), sharedToken)
    await page.goto(BASE_URL + '/chat')
    await expect(page).toHaveURL(/\/chat$/)
    return
  }
  await page.goto(BASE_URL + '/login')
  await page.locator('input[type="email"]').fill(EMAIL)
  await page.locator('input[type="password"]').fill(PASSWORD)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await expect(page).toHaveURL(/\/chat$/)
  sharedToken = await page.evaluate(() => localStorage.getItem('drugminer_access_token'))
}

async function canvasStats(canvas) {
  return canvas.evaluate((element) => {
    const gl = element.getContext('webgl2') || element.getContext('webgl')
    if (!gl) return { width: element.width, height: element.height, available: false }
    const width = gl.drawingBufferWidth
    const height = gl.drawingBufferHeight
    const pixels = new Uint8Array(width * height * 4)
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
    const step = Math.max(4, Math.floor(pixels.length / 50_000 / 4) * 4)
    let min = 255
    let max = 0
    let opaque = 0
    let hash = 2166136261
    for (let index = 0; index < pixels.length; index += step) {
      const red = pixels[index]
      const green = pixels[index + 1]
      const blue = pixels[index + 2]
      const alpha = pixels[index + 3]
      const luminance = Math.round((red + green + blue) / 3)
      min = Math.min(min, luminance)
      max = Math.max(max, luminance)
      if (alpha > 0) opaque += 1
      hash ^= red + green * 3 + blue * 7 + alpha * 11
      hash = Math.imul(hash, 16777619)
    }
    return { width, height, available: true, min, max, opaque, hash: hash >>> 0 }
  })
}

test('literature workbench returns and opens traceable records', async ({ page }) => {
  await signIn(page)
  await page.goto(BASE_URL + '/tools/literature')
  await page.locator('input[maxlength="500"]').fill('EGFR inhibitor')
  await page.getByRole('button', { name: 'Search literature' }).click()
  const firstRecord = page.locator('button').filter({ hasText: 'PMID:' }).first()
  await expect(firstRecord).toBeVisible({ timeout: 30_000 })
  await firstRecord.click()
  await expect(page.getByText('Abstract', { exact: true })).toBeVisible()
  await page.screenshot({ path: '/tmp/drugminer-literature-desktop.jpg', type: 'jpeg', quality: 70, fullPage: true })
})

test('Ketcher editor loads locally and exports a structure', async ({ page }) => {
  await signIn(page)
  await page.goto(BASE_URL + '/tools/draw')
  await expect(page.getByRole('heading', { name: 'Molecule Editor' })).toBeVisible()
  const smilesInput = page.getByLabel('SMILES')
  await expect(smilesInput).toBeVisible({ timeout: 45_000 })
  await expect(smilesInput).toHaveValue(/CC/)
  await expect(page.getByTestId('bonds')).toBeVisible({ timeout: 60_000 })
  await expect(page.locator('[role="alert"]')).toHaveCount(0)
  await page.getByRole('button', { name: 'Use structure' }).click()
  await expect(page.getByText('Current canonical SMILES')).toBeVisible()
  await expect(page.getByText(/Ketcher could not be loaded/)).toHaveCount(0)
  await page.screenshot({ path: '/tmp/drugminer-ketcher-desktop.jpg', type: 'jpeg', quality: 70 })
})

test('Molstar renders nonblank WebGL and responds to rotation', async ({ page }) => {
  await signIn(page)
  await page.goto(BASE_URL + '/tools/structure-viewer?smiles=CCO')
  const canvas = page.locator('.molstar-host canvas').first()
  await expect(canvas).toBeVisible({ timeout: 60_000 })
  await page.waitForTimeout(3_000)
  await expect(page.getByText('Loading structure...')).toHaveCount(0, { timeout: 60_000 })
  const before = await canvasStats(canvas)
  expect(before.available).toBeTruthy()
  expect(before.width).toBeGreaterThan(300)
  expect(before.height).toBeGreaterThan(200)
  expect(before.opaque).toBeGreaterThan(100)
  expect(before.max - before.min).toBeGreaterThan(8)

  await page.getByRole('button', { name: 'Rotate view' }).click()
  await page.waitForTimeout(750)
  const after = await canvasStats(canvas)
  expect(after.hash).not.toBe(before.hash)
  await page.screenshot({ path: '/tmp/drugminer-molstar-desktop.jpg', type: 'jpeg', quality: 70, fullPage: true })
})

test('chat attachments and mobile 3D layout remain contained', async ({ browser }) => {
  const desktop = await browser.newPage({ viewport: { width: 1365, height: 900 } })
  await signIn(desktop)
  await desktop.goto(BASE_URL + '/chat')
  await desktop.locator('input[type="file"]').setInputFiles({
    name: 'molecules.csv',
    mimeType: 'text/csv',
    buffer: Buffer.from('SMILES,Label\nCCO,1\n'),
  })
  await expect(desktop.getByText('molecules.csv')).toBeVisible({ timeout: 15_000 })
  await expect(desktop.getByText(/CCO,1/)).toHaveCount(0)
  await desktop.screenshot({ path: '/tmp/drugminer-chat-attachment.jpg', type: 'jpeg', quality: 70, fullPage: true })
  const attachmentBar = desktop.getByText('molecules.csv').locator('xpath=ancestor::div[contains(@class,"bg-primary-50")][1]')
  await attachmentBar.getByRole('button').click()
  const authToken = sharedToken
  await desktop.close()

  const mobile = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 })
  await mobile.addInitScript((token) => localStorage.setItem('drugminer_access_token', token), authToken)
  await mobile.goto(BASE_URL + '/tools/structure-viewer?smiles=CCO')
  const mobileCanvas = mobile.locator('.molstar-host canvas').first()
  await expect(mobileCanvas).toBeVisible({ timeout: 60_000 })
  await mobile.waitForTimeout(2_000)
  const overflow = await mobile.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  await expect(mobile.getByText('Loading structure...')).toHaveCount(0, { timeout: 60_000 })
  expect(overflow).toBeLessThanOrEqual(1)
  const stats = await canvasStats(mobileCanvas)
  expect(stats.available).toBeTruthy()
  expect(stats.max - stats.min).toBeGreaterThan(8)
  await mobile.screenshot({ path: '/tmp/drugminer-molstar-mobile.jpg', type: 'jpeg', quality: 70, fullPage: true })
  await mobile.close()
})

test('research campaign creates a draft and remains contained on mobile', async ({ page }) => {
  await signIn(page)
  const campaign = {
    id: 'campaign-browser-test',
    title: 'EGFR resistance landscape',
    objective: 'Prioritize testable hypotheses for inhibitors that retain activity against EGFR resistance variants.',
    disease: 'Non-small cell lung cancer',
    targets: ['EGFR'],
    constraints: { candidate_smiles: ['CCO'] },
    campaign_type: 'hypothesis_discovery',
    review_policy: 'standard',
    hypothesis_limit: 3,
    status: 'draft',
    current_stage: 'draft',
    active_run: null,
    stages: [],
    hypotheses: [],
    reviews: [],
    decisions: [],
    runs: [],
  }

  await page.route(/\/api\/research\/campaigns(?:\/[^?]+)?(?:\?.*)?$/, async (route) => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (request.method() === 'POST' && path.endsWith('/research/campaigns')) {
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
  await page.getByRole('button', { name: 'Load EGFR example' }).click()
  await expect(page.getByRole('button', { name: 'Hypothesis Discovery' })).toHaveClass(/bg-white/)
  await expect(page.getByLabel('Review policy')).toHaveValue('standard')
  await expect(page.getByLabel('Hypothesis count')).toHaveValue('3')
  await expect(page.getByLabel('Campaign title')).toHaveValue(campaign.title)
  await expect(page.getByLabel('Research objective')).toHaveValue(/retain activity against EGFR resistance variants/)
  await expect(page.getByLabel('Disease or research context')).toHaveValue(campaign.disease)
  await expect(page.getByLabel('Targets (comma separated)')).toHaveValue('EGFR')
  await expect(page.getByLabel('Candidate SMILES (one per line)')).toHaveValue(/COc1cc2ncnc/)
  await page.getByRole('button', { name: 'Save campaign' }).click()
  await expect(page).toHaveURL(new RegExp(`/research/${campaign.id}$`))
  await expect(page.getByRole('heading', { name: campaign.title })).toBeVisible()
  await expect(page.getByText('Not started')).toBeVisible()

  await page.setViewportSize({ width: 390, height: 844 })
  await page.reload()
  await expect(page.getByRole('heading', { name: campaign.title })).toBeVisible()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  expect(overflow).toBeLessThanOrEqual(1)
  await page.screenshot({ path: '/tmp/drugminer-campaign-mobile.jpg', type: 'jpeg', quality: 70, fullPage: true })
})
