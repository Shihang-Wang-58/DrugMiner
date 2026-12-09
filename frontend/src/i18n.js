import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'

import en from './locales/en.json'
import zh from './locales/zh.json'

// Get saved language or detect from browser
const getSavedLanguage = () => {
  const saved = localStorage.getItem('language')
  if (saved && ['en', 'zh'].includes(saved)) {
    return saved
  }
  // Detect browser language
  // const browserLang = navigator.language.toLowerCase()
  // if (browserLang.startsWith('zh')) {
  //   return 'zh'
  // }
  // Default to English
  return 'en'
}

i18n
  .use(initReactI18next)
  .init({
    resources: {
      en: { translation: en },
      zh: { translation: zh }
    },
    lng: getSavedLanguage(),
    fallbackLng: 'en',
    interpolation: {
      escapeValue: false // React already escapes values
    }
  })

// Save language preference
i18n.on('languageChanged', (lng) => {
  localStorage.setItem('language', lng)
  document.documentElement.lang = lng
})

export default i18n
