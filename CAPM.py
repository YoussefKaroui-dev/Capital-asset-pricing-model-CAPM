# -*- coding: utf-8 -*-
"""
Created on Wed Aug  6 10:59:32 2025

@author: Youssef
"""
"""
Le CAPM etablit une relation lineaire entre le rendement attendu dun actif et son risque mesure par beta
il repose sur lidee que les investisseurs exigent une compensation pour deux type de risques
1) taux sans risque; rendement investissement sans risque(ex bons du tresors)
2)prime de risque de marche le rendement supp attendu pour investir dans un actif risque par apport au taux sans risque ajuste par le niveau de risque systemathique de lactif
"""


import pandas as pd
#pour manipuler les donnees
import numpy as np
#calcul numerique
import yfinance as yf
#telecharger les donnees historique des prix des actifs 
from scipy.stats import linregress
#calculer le beta via regression lineaire
import matplotlib.pyplot as plt
#visualiser la security market line(SML)

#fonction pour calculer les rendements quotidiens
"""
calcule les rendements quotidiens dun DataFrame contenant les prix actifs financier
"""
def daily_return(df):
    """entree de la fonction(df)
    df est un DataFrame de la bib pandas contenant de donnees des prix(par exp les prix ajustee des actions sur plusieurs jours)
    chaque colonne represente une serie de prix pour un actif spe 
    """  
    df_daily_return=df.copy()
    """ creation dune copie
    on cree une copie pour eviter de modifier les donnees origine
    garabti sur le fait que les calculs sur des copies distinctes
    """
    for i in df.columns:
        df_daily_return[i]=df[i].pct_change()*100 #rendement quotidien en pourcentage
        df_daily_return[i][0]=0 #la 1ere ligne est def a 0((pas de rendement le premier jour))
    return df_daily_return

#parametres
stock_symbol= 'AAPL' #symbole de lactif 
market_symbol='^GSPC' #symbole de lindice de marche
start_date= '2018-01-01'
end_date='2023-01-01'
risk_free_rate=0.03
expected_market_return=0.08 #rendement attendu du marche

#telechargement des donnees historique
stock_data = yf.download(stock_symbol,start=start_date, end=end_date)['Adj Close']
market_data=yf.download(market_symbol, start=start_date, end=end_date)['Adj Close']

#creation d'un data frameavec les prix 
data= pd.DataFrame({'stock': stock_data,'market': market_data})

#calcul des rendements quotidiens 
daily_returns=daily_return(data)

#calcul du beta via regression lineaire
linregress(daily_returns['market'][1:],daily_returns['stock'][1:])

#calcul du beta via regression lineaire
slope, intercept, r_value, p_value, std_err = linregress(daily_returns['market'][1:], daily_returns['stock'][1:])
beta = slope  # La pente (slope) est le beta

#calcul du rendement attendu selon la formule CAPM
expected_return=risk_free_rate+beta*(expected_market_return-risk_free_rate)

#affichage 
print(f"beta de {stock_symbol}: {beta:.4f} ")
print(f"rendement attendu (CAPM) : {expected_return:.4%}" )

#visualisation de la SML
plt.figure(figsize=(10,6))
plt.plot([0,1], [risk_free_rate,expected_market_return], label='Security Market Line' , color='blue')
plt.plot(beta, expected_return, marker='o', markersize=10, color='red', label=f'{stock_symbol}')
plt.title('SML')
plt.xlabel('beta')
plt.ylabel('rendement attendu')
plt.legend()
plt.grid(True)
plt.show()