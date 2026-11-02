import type { Metadata } from 'next';
import './globals.css';
export const metadata:Metadata={title:'Drone Training · Observatory',description:'Private simulator training metrics and run history'};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en"><body>{children}</body></html>}
