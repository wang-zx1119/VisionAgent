import { createContext, useCallback, useContext } from 'react'

export type Locale = 'en' | 'zh'
export const LocaleContext = createContext<Locale>('en')
export function useCopy() {
  const locale = useContext(LocaleContext)
  return useCallback((zh: string, en: string) => locale === 'zh' ? zh : en, [locale])
}
