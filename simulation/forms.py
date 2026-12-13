from django import forms


class Step1Form(forms.Form):
    GENDER_CHOICES = [
        ('MALE', '男性'),
        ('FEMALE', '女性'),
    ]
    gender = forms.ChoiceField(
        label='性別',
        choices=GENDER_CHOICES,
        initial='MALE',
        widget=forms.Select(attrs={'class': 'form-select'})
    )
    current_age = forms.IntegerField(
        label='仕事開始年齢（現在の年齢）',
        initial=22,
        min_value=18,
        max_value=80,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    retire_age = forms.IntegerField(
        label='退職年齢',
        initial=65,
        min_value=30,
        max_value=90,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    current_income = forms.FloatField(
        label='現在の年収（万円）',
        initial=350,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    peak_age = forms.IntegerField(
        label='年収ピーク年齢',
        initial=50,
        min_value=20,
        max_value=85,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    peak_income = forms.FloatField(
        label='ピーク時の年収（万円）',
        initial=650,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    retire_income = forms.FloatField(
        label='退職直前の年収（万円）',
        initial=450,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )


class FamilyPlanForm(forms.Form):
    MARRIAGE_CHOICES = [
        ('SINGLE', '独身（予定なし）'),
        ('MARRIED', '既婚 / 結婚予定あり'),
    ]
    SPOUSE_JOB_CHOICES = [
        ('NONE', '無職・専業主婦（夫）'),
        ('EMPLOYEE', '会社員・公務員・パート等'),
    ]
    marriage_status = forms.ChoiceField(
        label='結婚ステータス',
        choices=MARRIAGE_CHOICES,
        initial='SINGLE',
        widget=forms.Select(attrs={'class': 'form-select', 'onchange': 'toggleMarriageFields()'})
    )
    user_marriage_age = forms.IntegerField(
        label='結婚時の年齢',
        required=False,
        initial=30,
        min_value=18,
        max_value=90,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    spouse_job_type = forms.ChoiceField(
        label='配偶者の働き方',
        choices=SPOUSE_JOB_CHOICES,
        required=False,
        initial='EMPLOYEE',
        widget=forms.Select(attrs={'class': 'form-select', 'onchange': 'toggleSpouseIncomeField()'})
    )
    spouse_income = forms.FloatField(
        label='配偶者の年収（万円）',
        required=False,
        initial=300,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    child_count = forms.IntegerField(
        label='子どもの人数（人）',
        required=False,
        initial=0,
        min_value=0,
        max_value=5,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )

    def clean(self):
        cleaned_data = super().clean()
        marriage_status = cleaned_data.get('marriage_status')
        user_marriage_age = cleaned_data.get('user_marriage_age')
        child_count = cleaned_data.get('child_count')

        if child_count is None:
            cleaned_data['child_count'] = 0

        if marriage_status == 'MARRIED' and user_marriage_age is None:
            cleaned_data['user_marriage_age'] = 30

        return cleaned_data


class Step2Form(forms.Form):
    exp_budget_phase1 = forms.FloatField(
        label='第1期間 年間教養娯楽費（万円）',
        initial=50,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    exp_budget_phase2 = forms.FloatField(
        label='第2期間 年間教養娯楽費（万円）',
        initial=30,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    exp_budget_phase3 = forms.FloatField(
        label='第3期間 年間教養娯楽費（万円）',
        initial=20,
        min_value=0,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )
    exp_budget_phase4 = forms.FloatField(
        label='第4期間 年間教養娯楽費（万円）',
        initial=10,
        min_value=0,
        required=False,
        widget=forms.NumberInput(attrs={'class': 'form-control'})
    )